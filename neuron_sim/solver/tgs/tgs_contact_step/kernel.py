"""Resident TGS contact sweeps with shared body state and substep traces."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.solver.tgs.tgs_apply_normal_impulse import kernel as tgs_apply_normal_impulse
from neuron_sim.solver.tgs.tgs_apply_tangent import kernel as tgs_apply_tangent
from neuron_sim.solver.tgs.tgs_friction_update import kernel as tgs_friction_update
from neuron_sim.solver.tgs.tgs_normal_impulse import kernel as tgs_normal_impulse
from neuron_sim.solver.tgs.tgs_normal_mass import kernel as tgs_normal_mass
from neuron_sim.solver.tgs.tgs_normal_velocity import kernel as tgs_normal_velocity
from neuron_sim.solver.tgs.tgs_tangent_response import kernel as tgs_tangent_response
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.types import Binding


class ContactTrace(NamedTuple):
    arm: np.ndarray
    gap: np.ndarray
    bounce: np.ndarray
    target: np.ndarray
    impulse: np.ndarray
    xpos: np.ndarray
    xquat: np.ndarray
    linear: np.ndarray
    angular: np.ndarray


BINDING = Binding("tgs_contact_step", ("xpos", "xquat", "linear", "angular", "inv_mass", "inv_inertia",
                                      "body", "anchor", "frame", "gap0", "friction", "restitution", "threshold",
                                      "valid"), ContactTrace._fields)


def _routes(cx, body, valid, nbody):
    ids = cx.binary("copy", body)
    masks = []
    for index in range(nbody):
        lower = cx.binary("ge", ids, index)
        upper = cx.binary("lt", ids, index + 1)
        cx.issue("mul", lower, lower, upper)
        cx.release(upper)
        for side in range(2):
            flag = lower.cols(side)
            cx.issue("mul", flag, flag, valid)
            masks.append(_math._join(cx, *([flag] * 9)))
        cx.release(lower)
    cx.release(ids)
    return masks


def _route(cx, masks, state, slot=None, commit=None):
    rows = range(masks[0].shape[0]) if slot is None else (slot,)
    width = state.shape[1]
    pair = commit
    if pair is None:
        pair = cx.temp(len(rows), 2 * width)
        cx.issue("fill", pair, pair, 0.)
    for row, contact in enumerate(rows):
        for index, mask in enumerate(masks):
            endpoint = pair.rows(row, 1).cols(index % 2 * width, width)
            rigid = state.rows(index // 2, 1)
            dst, src = (endpoint, rigid) if commit is None else (rigid, endpoint)
            cx.issue("copy_if", dst, src, mask.rows(contact, 1).cols(0, width))
    return pair


def _arms(cx, masks, orientation, anchor):
    matrix = _math.emit_quat_to_mat(cx, orientation)
    pair = _route(cx, masks, matrix)
    cx.release(matrix)
    arms = [_math.emit_mat_vec(cx, pair.cols(9 * side, 9), anchor.cols(3 * side, 3)) for side in range(2)]
    result = _math._join(cx, *arms)
    _math._release(cx, pair, *arms)
    return result


def _bounds(cx, speed, gap, duration, effective, closed, restitution, threshold):
    end = cx.binary("scale", speed, duration)
    cx.issue("add", end, gap, end)
    closing = cx.binary("lt", speed, 0.)
    touching = cx.binary("le", end, 0.)
    zero = cx.binary("fill", speed, 0.)
    mobile = cx.binary("greater", effective, zero)
    cx.issue("mul", closing, closing, touching)
    cx.issue("mul", closing, closing, mobile)
    first = cx.binary("greater", closing, closed)
    cx.issue("add", closed, closed, first)
    _math._release(cx, end, closing, touching, mobile)
    magnitude = cx.binary("neg", speed)
    fast = cx.binary("greater", magnitude, threshold)
    enabled = cx.binary("greater", restitution, zero)
    cx.issue("mul", first, first, fast)
    cx.issue("mul", first, first, enabled)
    candidate = cx.binary("mul", magnitude, restitution)
    bounce = cx.select(first, candidate, 0.)
    target = cx.binary("scale", gap, float(-np.float32(1) / np.float32(duration)))
    higher = cx.binary("greater", bounce, target)
    cx.issue("mul", higher, higher, first)
    cx.issue("copy_if", target, bounce, higher)
    _math._release(cx, zero, first, magnitude, fast, enabled, candidate, higher)
    return bounce, target


def _sweep(cx, masks, slot, velocity, spin, mass, inertia, arm, frame, effective, response, target,
           friction, valid, impulse):
    linear, angular = (_route(cx, masks, state, slot) for state in (velocity, spin))
    normal, tangent = frame.cols(0, 3), frame.cols(3, 6)
    speed = tgs_normal_velocity.emit(cx, linear, angular, arm, normal, valid)
    total, delta = tgs_normal_impulse.emit(cx, speed, target, effective, impulse.cols(0), valid)
    cx.issue("copy", impulse.cols(0), total)
    updated = tgs_apply_normal_impulse.emit(cx, linear, angular, mass, inertia, arm, normal, delta, valid)
    _math._release(cx, linear, angular, speed, total, delta)
    points = []
    for offset in (0, 3):
        point = _math.emit_cross(cx, updated[1].cols(offset, 3), arm.cols(offset, 3))
        cx.issue("add", point, updated[0].cols(offset, 3), point)
        points.append(point)
    relative = cx.binary("sub", points[1], points[0])
    speeds = [_math.emit_dot3(cx, tangent.cols(offset, 3), relative) for offset in (0, 3)]
    slip = _math._join(cx, *speeds)
    _math._release(cx, *points, relative, *speeds)
    total, delta, active = tgs_friction_update.emit(cx, slip, response, impulse.cols(1, 2), impulse.cols(0),
                                                   friction, valid)
    cx.issue("copy", impulse.cols(1, 2), total)
    final = tgs_apply_tangent.emit(cx, *updated, mass, inertia, arm, tangent, delta, valid)
    _route(cx, masks, velocity, slot, final[0])
    _route(cx, masks, spin, slot, final[1])
    _math._release(cx, *updated, slip, total, delta, active, *final)


def _advance(cx, displacement, orientation, velocity, spin, duration):
    delta = cx.binary("scale", velocity, duration)
    cx.issue("add", displacement, displacement, delta)
    axis, speed = emit_normalize3(cx, spin)
    angle = cx.binary("scale", speed, duration)
    rotation = _math.emit_axis_angle_to_quat(cx, axis, angle)
    product = _math.emit_quat_mul(cx, rotation, orientation)
    unit = _math._normalize_quat(cx, product)
    zero = cx.binary("fill", speed, 0.)
    moving = cx.binary("greater", speed, zero)
    for col in range(4):
        cx.issue("copy_if", orientation.cols(col), unit.cols(col), moving)
    _math._release(cx, delta, axis, speed, angle, rotation, product, unit, zero, moving)


def emit(cx, xpos, xquat, linear, angular, inv_mass, inv_inertia, body, anchor, frame, gap0, friction,
         restitution, threshold, valid, duration, substeps, iterations):
    """Borrow input tiles; return owned histories with step-major columns."""
    nbody, nslot = xpos.shape[0], body.shape[0]
    masks = _routes(cx, body, valid, nbody)
    mass, inertia = (_route(cx, masks, field) for field in (inv_mass, inv_inertia))
    anchor, frame, gap0 = (tgs_apply_normal_impulse._masked(cx, valid, field) for field in (anchor, frame, gap0))
    normal = frame.cols(0, 3)
    displacement = cx.binary("fill", xpos, 0.)
    orientation, velocity, spin = (cx.binary("copy", field) for field in (xquat, linear, angular))
    closed = cx.binary("fill", gap0, 0.)
    origin = cx.binary("fill", anchor, 0.)
    history = [cx.temp(nslot, width * substeps) for width in (6, 1, 1, 1, 3)]
    history.extend(cx.temp(nbody, width * substeps) for width in (3, 4, 3, 3))
    for step in range(substeps):
        arm = _arms(cx, masks, orientation, anchor)
        if step == 0:
            initial = cx.binary("copy", arm)
        motion = _route(cx, masks, displacement)
        change = cx.binary("sub", arm, initial)
        cx.issue("add", motion, motion, change)
        relative = cx.binary("sub", motion.cols(3, 3), motion.cols(0, 3))
        gap = _math.emit_dot3(cx, normal, relative)
        cx.issue("add", gap, gap0, gap)
        _math._release(cx, motion, change, relative)
        weight, effective = tgs_normal_mass.emit(cx, arm, origin, mass, inertia, normal, valid)
        response, active = tgs_tangent_response.emit(cx, mass, inertia, arm, frame.cols(3, 6), valid)
        pair = [_route(cx, masks, state) for state in (velocity, spin)]
        incoming = tgs_normal_velocity.emit(cx, *pair, arm, normal, valid)
        bounce, target = _bounds(cx, incoming, gap, duration, effective, closed, restitution, threshold)
        _math._release(cx, weight, active, *pair, incoming)
        impulse = cx.binary("fill", normal, 0.)
        fields = (mass, inertia, arm, frame, effective, response, target, friction, valid, impulse)
        for _ in range(iterations):
            for slot in range(nslot):
                _sweep(cx, masks, slot, velocity, spin, *(field.rows(slot, 1) for field in fields))
        _advance(cx, displacement, orientation, velocity, spin, duration)
        position = cx.binary("add", xpos, displacement)
        values = (arm, gap, bounce, target, impulse, position, orientation, velocity, spin)
        for output, value in zip(history, values, strict=True):
            width = value.shape[1]
            cx.issue("copy", output.cols(step * width, width), value)
        _math._release(cx, *values[:6], effective, response)
    _math._release(cx, *masks, mass, inertia, anchor, frame, gap0, displacement, orientation, velocity, spin,
                   closed, origin, initial)
    return tuple(history)


def build(m=None, G=1, *, nbody=2, nslot=1, timestep=1., substeps=1, iterations=1):
    for count in (nbody, nslot, substeps, iterations):
        if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count <= 0:
            raise ValueError("expected positive integer counts")
    duration = np.asarray(timestep, np.float32) / np.float32(substeps)
    if duration.ndim or not np.isfinite(duration) or duration <= 0:
        raise ValueError("expected a finite positive scalar timestep")
    if m is not None:
        return m.cache((__name__, G, nbody, nslot, float(duration), substeps, iterations),
                       lambda: build(G=G, nbody=nbody, nslot=nslot, timestep=timestep,
                                     substeps=substeps, iterations=iterations))
    cx = _conv.Context(G)
    inputs = [cx.temp(nbody, width) for width in (3, 4, 3, 3, 1, 9)]
    inputs.append(cx.temp(nslot, 2, nl.int32))
    inputs.extend(cx.temp(nslot, width) for width in (6, 9, 1, 1, 1, 1))
    inputs.append(cx.temp(nslot, 1, nl.int32))
    outputs = tuple(tile.slot for tile in emit(cx, *inputs, float(duration), substeps, iterations))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions["DMA"] = len(inputs) + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f"{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}")

    @nki.jit
    def kernel(xpos, xquat, linear, angular, inv_mass, inv_inertia, body, anchor, frame, gap0, friction,
               restitution, threshold, valid):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        sources = (xpos, xquat, linear, angular, inv_mass, inv_inertia, body, anchor, frame, gap0, friction,
                   restitution, threshold, valid)
        for index, source in enumerate(sources):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            target = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=slots[index])
            result.append(target)
        return tuple(result)

    types = (np.float32,) * 6 + (np.int32,) + (np.float32,) * 6 + (np.int32,)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)], types)


def tgs_contact_step(xpos, xquat, linear, angular, inv_mass, inv_inertia, body, anchor, frame, gap0,
                     friction, restitution, threshold, valid, timestep, substeps, iterations, *, G=1):
    nenv, nbody = xpos.shape[:2]
    nslot = valid.shape[1]
    kernel = build(G=G, nbody=nbody, nslot=max(1, nslot), timestep=timestep, substeps=substeps, iterations=iterations)
    state = (xpos, xquat, linear, angular, inv_mass, inv_inertia)
    if any(field.dtype != np.float32 for field in (*state, anchor, frame, gap0)):
        raise ValueError("expected float32 arrays")
    if valid.dtype != np.bool_ or body.dtype.kind not in 'iu':
        raise ValueError("expected boolean validity and integer body ids")
    ids = body[valid]
    if any(not (0 <= first < nbody and 0 <= second < nbody and first != second) for first, second in ids):
        raise ValueError("expected distinct in-range body ids")
    materials = [np.broadcast_to(np.asarray(value, np.float32), valid.shape)
                 for value in (friction, restitution, threshold)]
    contacts = (body, anchor, frame, gap0, *materials, valid)
    if not nslot:
        contacts = tuple(np.zeros((nenv, 1, *field.shape[2:]), field.dtype) for field in contacts)
    data = SimpleNamespace(nenv=nenv, **dict(zip(kernel.reads, (*state, *contacts), strict=True)))
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    tails = ((2, 3), (), (), (), (3,), (3,), (4,), (3,), (3,))
    result = []
    for index, tail in enumerate(tails):
        rows = nslot if index < 5 else nbody
        shape = (nenv, rows, substeps, *tail)
        if not nenv or not rows:
            result.append(np.empty(shape, np.float32))
        else:
            result.append(np.concatenate([batch[index] for batch in batches]).reshape(-1, *shape[1:])[:nenv])
    return ContactTrace(*result)
