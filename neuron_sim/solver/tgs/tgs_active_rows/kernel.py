"""Resident fixed-order TGS sweeps on standalone contact and rigid-body ports."""

from collections import namedtuple
from math import isfinite
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.solver.tgs.tgs_apply_normal_impulse import kernel as tgs_apply_normal_impulse
from neuron_sim.solver.tgs.tgs_normal_mass import kernel as tgs_normal_mass
from neuron_sim.solver.tgs.tgs_normal_velocity import kernel as tgs_normal_velocity
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.types import Binding

BINDING = Binding('tgs_active_rows',
                  ('xpos', 'xquat', 'linear', 'angular', 'inv_mass', 'inv_inertia', 'body', 'anchor', 'normal',
                   'gap0', 'valid', 'old_impulse', 'delta_linear', 'delta_angular'),
                  ('gap', 'predicted_gap', 'active', 'impulse', 'delta_impulse', 'xpos', 'xquat', 'linear', 'angular'))
ActiveRowsTrace = namedtuple('ActiveRowsTrace', BINDING.writes)


def _routes(cx, body, valid, nbody):
    routes = []
    for slot in range(body.shape[0]):
        masks = []
        for side in range(2):
            index = body.rows(slot, 1).cols(side)
            for target in range(nbody):
                below = cx.binary('le', index, target)
                above = cx.binary('ge', index, target)
                cx.issue('mul', below, below, above)
                cx.release(above)
                mask = cx.select(valid.rows(slot, 1), below, 0.)
                cx.release(below)
                masks.append((side, target, mask))
        routes.append(masks)
    return routes


def _transfer(cx, routes, state, pair=None):
    width = state.shape[1]
    gather = pair is None
    if gather:
        pair = cx.temp(len(routes), 2 * width)
        cx.issue('fill', pair, pair, 0.)
    for slot, masks in enumerate(routes):
        for side, target, mask in masks:
            for col in range(width):
                source = state.rows(target, 1).cols(col)
                dest = pair.rows(slot, 1).cols(side * width + col)
                if gather:
                    cx.issue('copy_if', dest, source, mask)
                else:
                    cx.issue('copy_if', source, dest, mask)
    return pair


def _arms(cx, routes, quat, local):
    rotation = _math.emit_quat_to_mat(cx, quat)
    matrices = _transfer(cx, routes, rotation)
    cx.release(rotation)
    arms = cx.temp(*local.shape)
    for side in range(2):
        vector = _math.emit_mat_vec(cx, matrices.cols(side * 9, 9), local.cols(side * 3, 3))
        cx.issue('copy', arms.cols(side * 3, 3), vector)
        cx.release(vector)
    cx.release(matrices)
    return arms


def _integrate(cx, quat, angular, duration, dest):
    axis, speed = emit_normalize3(cx, angular)
    angle = cx.binary('scale', speed, duration)
    rotation = _math.emit_axis_angle_to_quat(cx, axis, angle)
    product = _math.emit_quat_mul(cx, rotation, quat)
    unit = _math._normalize_quat(cx, product)
    cx.issue('copy', dest, quat)
    for col in range(4):
        cx.issue('copy_if', dest.cols(col), unit.cols(col), speed)
    for tile in (axis, speed, angle, rotation, product, unit):
        cx.release(tile)


def _visit(cx, route, linear, angular, mass, inertia, arms, normal, valid, response, effective, enabled,
           gap, predicted, active, impulse, duration):
    velocity = _transfer(cx, route, linear)
    spin = _transfer(cx, route, angular)
    free = tgs_normal_velocity.emit(cx, velocity, spin, arms, normal, valid)
    trial = cx.binary('mul', response, impulse)
    cx.issue('sub', free, free, trial)
    cx.issue('scale', free, free, duration)
    cx.issue('add', predicted, gap, free)
    close = cx.binary('le', predicted, 0.)
    cx.issue('mul', close, close, enabled)
    cx.issue('copy', active, close)
    candidate = cx.binary('scale', predicted, -1. / duration)
    cx.issue('mul', candidate, candidate, effective)
    total = cx.select(close, candidate, 0.)
    change = cx.binary('sub', total, impulse)
    cx.issue('copy', impulse, total)
    for tile in (free, trial, close, candidate, total):
        cx.release(tile)
    updated = tgs_apply_normal_impulse.emit(cx, velocity, spin, mass, inertia, arms, normal, change, valid)
    for state, pair in zip((linear, angular), updated, strict=True):
        _transfer(cx, route, state, pair)
        cx.release(pair)
    for tile in (velocity, spin, change):
        cx.release(tile)


def emit(cx, xpos, xquat, linear, angular, inv_mass, inv_inertia, body, anchor, normal, gap0, valid,
         old_impulse, delta_linear, delta_angular, *, duration, substeps, iterations):
    """Borrow inputs and return five slot histories and four body histories in SBUF."""
    nbody, nslot = xpos.shape[0], body.shape[0]
    rows = [cx.temp(nslot, substeps, nl.int32 if name == 'active' else nl.float32) for name in BINDING.writes[:5]]
    states = [cx.temp(nbody, width * substeps) for width in (3, 4, 3, 3)]
    routes = _routes(cx, body, valid, nbody)
    mass = _transfer(cx, routes, inv_mass)
    inertia = _transfer(cx, routes, inv_inertia)
    local = cx.binary('fill', anchor, 0.)
    direction = cx.binary('fill', normal, 0.)
    for source, dest in ((anchor, local), (normal, direction)):
        for col in range(source.shape[1]):
            cx.issue('copy_if', dest.cols(col), source.cols(col), valid)
    zero = cx.binary('fill', gap0, 0.)
    com = cx.binary('fill', local, 0.)
    displacement = cx.binary('fill', xpos, 0.)
    initial = _arms(cx, routes, xquat, local)
    for step in range(substeps):
        gap, predicted, active, impulse, delta = (field.cols(step) for field in rows)
        pos, quat, velocity, spin = (field.cols(step * width, width)
                                     for field, width in zip(states, (3, 4, 3, 3), strict=True))
        cx.issue('add', velocity, linear, delta_linear.cols(3 * step, 3))
        cx.issue('add', spin, angular, delta_angular.cols(3 * step, 3))
        arms = _arms(cx, routes, xquat, local) if step else initial
        cx.issue('fill', gap, gap, 0.)
        cx.issue('copy_if', gap, gap0, valid)
        if step:
            motion = _transfer(cx, routes, displacement)
            shift = cx.binary('sub', arms, initial)
            cx.issue('add', motion, motion, shift)
            relative = cx.binary('sub', motion.cols(3, 3), motion.cols(0, 3))
            distance = _math.emit_dot3(cx, direction, relative)
            cx.issue('add', gap, gap, distance)
            for tile in (motion, shift, relative, distance):
                cx.release(tile)
        response, effective = tgs_normal_mass.emit(cx, arms, com, mass, inertia, direction, valid)
        enabled = cx.binary('greater', response, zero)
        start = cx.select(enabled, old_impulse, 0.) if not step else zero
        cx.issue('copy', impulse, start)
        fields = (mass, inertia, arms, direction, valid, response, effective, enabled, gap, predicted, active, impulse)
        for _ in range(iterations):
            for slot, route in enumerate(routes):
                _visit(cx, [route], velocity, spin, *(field.rows(slot, 1) for field in fields), duration)
        cx.issue('sub', delta, impulse, start)
        for tile in (response, effective, enabled, arms if step else start):
            cx.release(tile)
        advance = cx.binary('scale', velocity, duration)
        cx.issue('add', displacement, displacement, advance)
        cx.release(advance)
        cx.issue('add', pos, xpos, displacement)
        _integrate(cx, xquat, spin, duration, quat)
        xquat, linear, angular = quat, velocity, spin
    for masks in routes:
        for _, _, mask in masks:
            cx.release(mask)
    for tile in (mass, inertia, local, direction, zero, com, displacement, initial):
        cx.release(tile)
    return (*rows, *states)


def build(nbody, nslot, timestep, substeps, iterations, G=1):
    """Specialize fixed capacities and time grid, not per-environment contact data."""
    for count in (nbody, nslot, substeps, iterations):
        if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count <= 0:
            raise ValueError('expected positive integer dimensions and sweep counts')
    duration = np.asarray(timestep, np.float32) / np.float32(substeps)
    if duration.ndim or not np.isfinite(duration) or duration <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    cx = _conv.Context(G)
    shapes_in = ([(nbody, width) for width in (3, 4, 3, 3, 1, 9)] +
                 [(nslot, width) for width in (2, 6, 3, 1, 1, 1)] + [(nbody, 3 * substeps)] * 2)
    types = tuple(np.int32 if name in ('body', 'valid') else np.float32 for name in BINDING.reads)
    inputs = [cx.temp(*shape, nl.int32 if dtype == np.int32 else nl.float32)
              for shape, dtype in zip(shapes_in, types, strict=True)]
    result = emit(cx, *inputs, duration=float(duration), substeps=substeps, iterations=iterations)
    outputs = tuple(tile.slot for tile in result)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(xpos, xquat, linear, angular, inv_mass, inv_inertia, body, anchor, normal, gap0, valid,
               old_impulse, delta_linear, delta_angular):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        fields = (xpos, xquat, linear, angular, inv_mass, inv_inertia, body, anchor, normal, gap0, valid,
                  old_impulse, delta_linear, delta_angular)
        for index, field in enumerate(fields):
            nisa.dma_copy(dst=slots[index], src=field)
        _conv.execute_ops(slots, ops)
        history = []
        for port in outputs:
            out = nl.ndarray(shapes[port], dtypes[port], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[port])
            history.append(out)
        return tuple(history)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], types)


def unpack(batches, nenv, substeps):
    fields = []
    for name, chunks in zip(BINDING.writes, zip(*batches, strict=True), strict=True):
        tail = (substeps,) if name in BINDING.writes[:5] else (substeps, 4 if name == 'xquat' else 3)
        value = np.concatenate(chunks).reshape(-1, chunks[0].shape[2], *tail)[:nenv]
        fields.append(value.astype(bool) if name == 'active' else value)
    return ActiveRowsTrace(*fields)


def tgs_active_rows(xpos, xquat, linear, angular, inv_mass, inv_inertia, body, anchor, normal, gap0,
                    valid, timestep, substeps, iterations, old_impulse=0, delta_linear=None, delta_angular=None,
                    *, G=1):
    """Run a frame on float32 arrays; pad a zero-capacity frame with one invalid row for free motion."""
    nenv, nbody = xpos.shape[:2]
    nslot = valid.shape[1]
    kernel = build(nbody, max(1, nslot), timestep, substeps, iterations, G)
    if valid.dtype != np.bool_ or body.dtype.kind not in 'iu':
        raise TypeError('expected boolean validity and integer body ids')
    if any(not (0 <= first < nbody and 0 <= second < nbody and first != second) for first, second in body[valid]):
        raise ValueError('expected distinct in-range body ids')
    old = np.broadcast_to(np.asarray(old_impulse, np.float32), valid.shape)
    if any(not isfinite(value) or value < 0 for value in old[valid]):
        raise ValueError('expected finite nonnegative old impulses')
    increments = [np.zeros((nenv, nbody, substeps, 3), np.float32) if value is None else value
                  for value in (delta_linear, delta_angular)]
    fields = xpos, xquat, linear, angular, inv_mass, inv_inertia, body, anchor, normal, gap0, valid, old, *increments
    if any(value.dtype != np.float32 for value, dtype in zip(fields, kernel.dtypes, strict=True)
           if dtype == np.float32):
        raise TypeError('expected float32 state and geometry')
    if not nenv:
        rows = [np.empty((0, nslot, substeps), bool if name == 'active' else np.float32)
                for name in kernel.writes[:5]]
        states = [np.empty((0, nbody, substeps, width), np.float32) for width in (3, 4, 3, 3)]
        return ActiveRowsTrace(*rows, *states)
    ports = dict(zip(kernel.reads, fields, strict=True))
    if not nslot:
        for name in ('body', 'anchor', 'normal', 'gap0', 'valid', 'old_impulse'):
            field = ports[name]
            ports[name] = np.zeros((nenv, 1, *field.shape[2:]), field.dtype)
    data = SimpleNamespace(nenv=nenv, **ports)
    result = unpack([kernel.simulate_batch(*args) for args in kernel.batches(data)], nenv, substeps)
    return ActiveRowsTrace(*(field[:, :nslot] for field in result[:5]), *result[5:])
