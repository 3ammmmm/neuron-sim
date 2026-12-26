"""One compliant TGS substep, with explicit recurrent body-state ports."""

from collections import namedtuple
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.solver.tgs.tgs_apply_normal_impulse import kernel as tgs_apply_normal_impulse
from neuron_sim.solver.tgs.tgs_normal_impulse import kernel as tgs_normal_impulse
from neuron_sim.solver.tgs.tgs_normal_mass import kernel as tgs_normal_mass
from neuron_sim.solver.tgs.tgs_normal_velocity import kernel as tgs_normal_velocity
from neuron_sim.primitives.prim_recip import emit_recip, emit_recip_or
from neuron_sim.types import Binding

_STATE = ('displacement', 'xquat', 'linear', 'angular')
_TRACE = ('arm', 'gap', 'response', 'bias', 'softness', 'impulse', 'xpos', 'xquat', 'linear', 'angular',
          'delta_impulse', 'active')
ComplianceTrace = namedtuple('ComplianceTrace', _TRACE)
BINDING = Binding('tgs_compliance', _STATE + ('xpos0', 'xquat0', 'inv_mass', 'inv_inertia', 'body', 'anchor',
                  'normal', 'gap0', 'compliance', 'damping', 'timestep', 'valid'), ('displacement', *_TRACE))


def _copy_if(cx, dest, source, mask):
    for col in range(source.shape[1]):
        cx.issue('copy_if', dest.cols(col), source.cols(col), mask)


def _routes(cx, body, nbody):
    routes = []
    for side in range(2):
        index = cx.binary('copy', body.cols(side))
        masks = []
        for row in range(nbody):
            lower = cx.binary('ge', index, float(row))
            upper = cx.binary('lt', index, float(row + 1))
            cx.issue('mul', lower, lower, upper)
            cx.release(upper)
            masks.append(lower)
        cx.release(index)
        routes.append(masks)
    return routes


def _pair(cx, routes, field, slot=None):
    rows = routes[0][0].shape[0] if slot is None else 1
    width = field.shape[1]
    pair = cx.temp(rows, 2 * width)
    cx.issue('fill', pair, pair, 0.)
    for side, masks in enumerate(routes):
        for row, mask in enumerate(masks):
            for contact in range(rows):
                selected = mask.rows(contact if slot is None else slot, 1)
                _copy_if(cx, pair.rows(contact, 1).cols(side * width, width), field.rows(row, 1), selected)
    return pair


def _geometry(cx, routes, anchor, normal, gap0, valid, displacement, xquat, xquat0):
    current = _pair(cx, routes, xquat)
    initial = _pair(cx, routes, xquat0)
    motion = _pair(cx, routes, displacement)
    arm = cx.binary('fill', anchor, 0.)
    for side in range(2):
        local = anchor.cols(side * 3, 3)
        start = _math.emit_rotate(cx, local, initial.cols(side * 4, 4))
        lever = _math.emit_rotate(cx, local, current.cols(side * 4, 4))
        _copy_if(cx, arm.cols(side * 3, 3), lever, valid)
        shift = motion.cols(side * 3, 3)
        cx.issue('sub', lever, lever, start)
        cx.issue('add', shift, shift, lever)
        _math._release(cx, start, lever)
    relative = cx.binary('sub', motion.cols(3, 3), motion.cols(0, 3))
    change = _math.emit_dot3(cx, normal, relative)
    cx.issue('add', change, gap0, change)
    gap = cx.select(valid, change, 0.)
    _math._release(cx, current, initial, motion, relative, change)
    return arm, gap


def _coefficients(cx, duration, compliance, damping, gap, response, valid):
    step = cx.binary('fill', gap, 1.)
    cx.issue('mul_rows', step, step, duration)
    scale = cx.binary('mul', compliance, damping)
    cx.issue('add', scale, step, scale)
    denominator = cx.select(valid, scale, 1.)
    product = cx.binary('mul', step, denominator)
    inverse = emit_recip(cx, product)
    cx.issue('mul', inverse, compliance, inverse)
    softness = cx.select(valid, inverse, 0.)
    zero = cx.binary('fill', gap, 0.)
    positive = cx.binary('greater', gap, zero)
    cx.issue('copy_if', denominator, step, positive)
    bias = emit_recip(cx, denominator)
    cx.issue('mul', bias, gap, bias)
    active = cx.binary('greater', response, zero)
    diagonal = cx.binary('add', response, softness)
    mass = emit_recip_or(cx, diagonal, active, 0.)
    _math._release(cx, denominator, step, scale, product, inverse, zero, positive, diagonal)
    return bias, softness, active, mass


def _solve(cx, routes, linear, angular, mass, inertia, arm, normal, active, bias, softness, effective, iterations):
    impulse = cx.binary('fill', bias, 0.)
    changes = cx.temp(bias.shape[0], iterations)
    target = cx.temp(1, 1)
    cx.issue('fill', target, target, 0.)
    for sweep in range(iterations):
        for slot in range(bias.shape[0]):
            velocity = _pair(cx, routes, linear, slot)
            spin = _pair(cx, routes, angular, slot)
            lever, direction, enabled = (tile.rows(slot, 1) for tile in (arm, normal, active))
            residual = tgs_normal_velocity.emit(cx, velocity, spin, lever, direction, enabled)
            previous = impulse.rows(slot, 1)
            penalty = cx.binary('mul', softness.rows(slot, 1), previous)
            cx.issue('add', residual, residual, bias.rows(slot, 1))
            cx.issue('add', residual, residual, penalty)
            updated, delta = tgs_normal_impulse.emit(cx, residual, target, effective.rows(slot, 1), previous, enabled)
            cx.issue('copy', previous, updated)
            cx.issue('copy', changes.rows(slot, 1).cols(sweep), delta)
            results = tgs_apply_normal_impulse.emit(cx, velocity, spin, mass.rows(slot, 1), inertia.rows(slot, 1),
                                                    lever, direction, delta, enabled)
            for field, pair in zip((linear, angular), results, strict=True):
                for side, masks in enumerate(routes):
                    for row, mask in enumerate(masks):
                        _copy_if(cx, field.rows(row, 1), pair.cols(side * 3, 3), mask.rows(slot, 1))
            _math._release(cx, velocity, spin, residual, penalty, updated, delta, *results)
    cx.release(target)
    return impulse, changes


def _integrate(cx, xquat, angular, duration):
    axis, speed = _math.emit_normalize3(cx, angular)
    angle = cx.binary('mul_rows', speed, duration)
    rotation = _math.emit_axis_angle_to_quat(cx, axis, angle)
    product = _math.emit_quat_mul(cx, rotation, xquat)
    unit = _math._normalize_quat(cx, product)
    result = cx.binary('copy', xquat)
    _copy_if(cx, result, unit, speed)
    _math._release(cx, axis, speed, angle, rotation, product, unit)
    return result


def emit(cx, displacement, xquat, linear, angular, xpos0, xquat0, inv_mass, inv_inertia, body, anchor, normal,
         gap0, compliance, damping, timestep, valid, *, substeps, iterations):
    """Borrow all inputs; return displacement and trace tiles for one complete substep."""
    routes = _routes(cx, body, linear.shape[0])
    arm, gap = _geometry(cx, routes, anchor, normal, gap0, valid, displacement, xquat, xquat0)
    mass = _pair(cx, routes, inv_mass)
    inertia = _pair(cx, routes, inv_inertia)
    origin = cx.binary('fill', arm, 0.)
    response, unused = tgs_normal_mass.emit(cx, arm, origin, mass, inertia, normal, valid)
    _math._release(cx, origin, unused)
    duration = cx.binary('scale', timestep, 1. / substeps)
    bias, softness, active, effective = _coefficients(cx, duration, compliance, damping, gap, response, valid)
    linear, angular = cx.binary('copy', linear), cx.binary('copy', angular)
    impulse, changes = _solve(cx, routes, linear, angular, mass, inertia, arm, normal, active, bias, softness,
                              effective, iterations)
    for masks in routes:
        _math._release(cx, *masks)
    _math._release(cx, mass, inertia, effective)
    step = cx.binary('fill', inv_mass, 1.)
    cx.issue('mul_rows', step, step, duration)
    shift = _math.emit_scale_add(cx, displacement, step, linear)
    xpos = cx.binary('add', xpos0, shift)
    quat = _integrate(cx, xquat, angular, duration)
    flags = cx.temp(*active.shape, nl.int32)
    cx.issue('copy', flags, active)
    _math._release(cx, step, duration, active)
    return shift, arm, gap, response, bias, softness, impulse, xpos, quat, linear, angular, changes, flags


def build(nbody, nslot, substeps, iterations, G=1):
    if any(type(size) is not int or size < 1 for size in (nbody, nslot, substeps, iterations)):
        raise ValueError('expected positive body, slot, substep and iteration counts')
    cx = _conv.Context(G)
    fields = [cx.temp(nbody, width) for width in (3, 4, 3, 3, 3, 4, 1, 9)]
    fields.append(cx.temp(nslot, 2, nl.int32))
    fields.extend(cx.temp(nslot, width) for width in (6, 3, 1, 1, 1))
    fields.extend((cx.temp(1, 1), cx.temp(nslot, 1, nl.int32)))
    outputs = tuple(tile.slot for tile in emit(cx, *fields, substeps=substeps, iterations=iterations))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(fields) + len(outputs)

    @nki.jit
    def kernel(displacement, xquat, linear, angular, xpos0, xquat0, inv_mass, inv_inertia, body, anchor, normal,
               gap0, compliance, damping, timestep, valid):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (displacement, xquat, linear, angular, xpos0, xquat0, inv_mass, inv_inertia, body, anchor, normal,
                  gap0, compliance, damping, timestep, valid)
        for index, field in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=field)
        _conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            output = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            result.append(output)
        return tuple(result)

    types = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in dtypes[:len(fields)])
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(fields)], types)


def tgs_compliance(xpos, xquat, linear, angular, inv_mass, inv_inertia, body, anchor, normal, gap0,
                   compliance, damping, valid, timestep, substeps, iterations, *, G=1, launch=None):
    """Run the same leaf repeatedly, forwarding its four physical state arrays without repacking."""
    for count in (substeps, iterations):
        if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count < 1:
            raise ValueError('expected positive substep and iteration counts')
    substeps, iterations = int(substeps), int(iterations)
    fields = (xpos, xquat, linear, angular, inv_mass, inv_inertia, anchor, normal, gap0)
    if any(field.dtype != np.float32 for field in fields) or valid.dtype != np.bool_ or body.dtype.kind not in 'iu':
        raise TypeError('expected float32 fields, integer ids and boolean validity')
    nenv, nbody = xpos.shape[:2]
    nslot = gap0.shape[1]
    timestep = np.asarray(timestep, np.float32)
    if timestep.ndim or not np.isfinite(timestep) or timestep <= 0:
        raise ValueError('expected a positive finite timestep')
    if valid.shape == gap0.shape:
        valid = np.broadcast_to(valid[..., None], (*gap0.shape, substeps))
    if valid.shape != (*gap0.shape, substeps):
        raise ValueError('expected slot or slot-by-substep validity')
    used = valid.any(axis=2)
    ids = body[used]
    if (ids < 0).any() or (ids >= nbody).any() or (ids[:, 0] == ids[:, 1]).any():
        raise ValueError('expected distinct in-range body ids')
    compliance, damping = (np.broadcast_to(np.asarray(value, np.float32), gap0.shape)
                           for value in (compliance, damping))
    for value in (compliance, damping):
        selected = value[used]
        if not np.isfinite(selected).all() or (selected < 0).any():
            raise ValueError('expected finite nonnegative compliance and damping')
    if not nslot:
        body, anchor, normal, gap0, compliance, damping, valid = (
            np.zeros((nenv, 1, *value.shape[2:]), value.dtype)
            for value in (body, anchor, normal, gap0, compliance, damping, valid))
    kernel = build(nbody, max(1, nslot), substeps, iterations, G)
    data = SimpleNamespace(nenv=nenv, displacement=np.zeros_like(xpos), xquat=xquat, linear=linear, angular=angular,
                           xpos0=xpos, xquat0=xquat, inv_mass=inv_mass, inv_inertia=inv_inertia, body=body,
                           anchor=anchor, normal=normal, gap0=gap0, compliance=compliance, damping=damping,
                           timestep=np.broadcast_to(timestep, (nenv,)), valid=valid[..., 0])
    history = {name: [] for name in _TRACE}
    batch = 128 * G
    for index, args in enumerate(kernel.batches(data)):
        state = args[:4]
        indices = np.arange(index * batch, (index + 1) * batch)
        indices[indices >= nenv] = 0
        records = []
        for step in range(substeps):
            enabled = np.ascontiguousarray(valid[indices, :, step], np.int32).reshape(kernel.shapes[-1])
            inputs = (*state, *args[4:-1], enabled)
            outputs = kernel.simulate_batch(*inputs) if launch is None else launch(kernel, *inputs)
            ports = dict(zip(kernel.writes, outputs, strict=True))
            state = tuple(ports[name] for name in _STATE)
            records.append(ports)
        for name in history:
            history[name].append(np.stack([record[name] for record in records], axis=3))

    def unpack(name):
        rows = nbody if name in ('xpos', 'xquat', 'linear', 'angular') else nslot
        tail = {'arm': (2, 3), 'xpos': (3,), 'xquat': (4,), 'linear': (3,), 'angular': (3,),
                'delta_impulse': (iterations,)}.get(name, ())
        if not nenv or not rows:
            return np.empty((nenv, rows, substeps, *tail), bool if name == 'active' else np.float32)
        array = np.concatenate(history[name]).reshape(-1, rows, substeps, *tail)[:nenv]
        return array.astype(bool) if name == 'active' else array

    return ComplianceTrace(*(unpack(name) for name in _TRACE))
