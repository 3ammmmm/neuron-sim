"""Standalone TGS frame cache and first-substep impulse transfer."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.solver.tgs.friction_disk_projection import kernel as friction_disk_projection
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding


class FrameHistory(NamedTuple):
    contact_id: np.ndarray
    body: np.ndarray
    anchor: np.ndarray
    valid: np.ndarray
    frame: np.ndarray
    impulse: np.ndarray
    timestep: np.ndarray


class WarmStart(NamedTuple):
    source: np.ndarray
    impulse: np.ndarray
    linear: np.ndarray
    angular: np.ndarray


_OLD = tuple("old_" + name for name in FrameHistory._fields)
SAVE = Binding("save_frame_history", (*FrameHistory._fields, "enabled"), _OLD)
BINDING = Binding("tgs_frame_warmstart", (*FrameHistory._fields[:5], "friction", "arm", "linear", "angular",
                  "inv_mass", "inv_inertia", "timestep", "substep", "enabled", "anchor_tol", *_OLD), WarmStart._fields)


def _lower(slots, ops):
    for op, dst, left, right in ops:
        if op == "xor_id":
            nisa.tensor_tensor(dst=_conv._view(slots, dst), data1=_conv._view(slots, left),
                               data2=_conv._view(slots, right), op=nl.bitwise_xor, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, ((op, dst, left, right),))


def _repeat(cx, row, count):
    result = cx.temp(count, row.shape[1], cx.dtypes[row.slot])
    for index in range(count):
        cx.issue("copy", result.rows(index, 1), row)
    return result


def _same(cx, ids, body, other_ids, other_body):
    different = cx.temp(*ids.shape, nl.int32)
    cx.ops.append(("xor_id", different.ref(), ids.ref(), other_ids.ref()))
    cx.instructions["Vector"] += 1
    result = cx.binary("fill", ids, 1.)
    zero = cx.binary("fill", ids, 0.)
    cx.issue("copy_if", result, zero, different)
    cx.release(different)
    delta = cx.binary("sub", body, other_body)
    for side in range(2):
        cx.issue("copy_if", result, zero, delta.cols(side))
    cx.release(delta)
    cx.release(zero)
    return result


def _live(cx, ids, body, anchor, valid, enabled):
    live = cx.binary("ge", ids, 0)
    cx.issue("mul", live, live, valid)
    cx.issue("mul", live, live, enabled)
    zero = cx.binary("fill", live.rows(0, 1), 0.)
    for index in range(ids.shape[0]):
        current = live.rows(index, 1)
        for prev in range(index):
            same = _same(cx, ids.rows(index, 1), body.rows(index, 1), ids.rows(prev, 1), body.rows(prev, 1))
            cx.issue("mul", same, same, live.rows(prev, 1))
            diff = cx.binary("sub", anchor.rows(index, 1), anchor.rows(prev, 1))
            cx.issue("mask_bits", diff, diff, 0x7fffffff)
            for axis in range(6):
                cx.issue("copy_if", same, zero, diff.cols(axis))
            cx.issue("copy_if", current, zero, same)
            cx.release(diff)
            cx.release(same)
    cx.release(zero)
    return live


def _masked(cx, mask, value):
    result = cx.temp(*value.shape, cx.dtypes[value.slot])
    cx.issue("fill", result, result, 0)
    for col in range(value.shape[1]):
        cx.issue("copy_if", result.cols(col), value.cols(col), mask)
    return result


def emit_save(cx, ids, body, anchor, valid, frame, impulse, timestep, enabled):
    live = _live(cx, ids, body, anchor, valid, enabled)
    result = tuple(_masked(cx, live, field) for field in (ids, body, anchor, valid, frame, impulse))
    cx.release(live)
    return (*result, cx.binary("copy", timestep))


def _cost(cx, current, old, available, tolerance_sq):
    count = available.shape[0]
    ids, body, anchor = [_repeat(cx, field, count) for field in current]
    match = _same(cx, ids, body, *old[:2])
    cx.release(ids)
    cx.release(body)
    cx.issue("mul", match, match, available)
    cx.issue("sub", anchor, old[2], anchor)
    distances = []
    for side in range(2):
        vector = anchor.cols(3 * side, 3)
        squared = _math.emit_dot3(cx, vector, vector)
        far = cx.binary("greater", squared, tolerance_sq)
        zero = cx.binary("fill", far, 0.)
        cx.issue("copy_if", match, zero, far)
        cx.release(far)
        cx.release(zero)
        distances.append(squared)
    cx.release(anchor)
    cost = cx.binary("add", *distances)
    for distance in distances:
        cx.release(distance)
    return match, cost


def _claim(cx, current, live, old, valid, world, tolerance):
    count = valid.shape[0]
    available = cx.binary("copy", valid)
    bound = _repeat(cx, tolerance, count)
    cx.issue("mul", bound, bound, bound)
    source = cx.binary("fill", live, -1.)
    selected = cx.temp(live.shape[0], 3)
    cx.issue("fill", selected, selected, 0.)
    zero = cx.binary("fill", live.rows(0, 1), 0.)
    for index in range(live.shape[0]):
        match, cost = _cost(cx, [field.rows(index, 1) for field in current], old, available, bound)
        cx.issue("mul_rows", match, match, live.rows(index, 1))
        best = cx.binary("fill", zero, float(np.finfo(np.float32).max))
        winner = source.rows(index, 1)
        for slot in range(count):
            value = cost.rows(slot, 1)
            take = cx.binary("greater", best, value)
            cx.issue("mul", take, take, match.rows(slot, 1))
            cx.issue("copy_if", best, value, take)
            number = cx.binary("fill", zero, float(slot))
            cx.issue("copy_if", winner, number, take)
            cx.release(number)
            cx.release(take)
        for tile in (match, cost, best):
            cx.release(tile)
        for slot in range(count):
            chosen = cx.binary("offset", winner, -float(slot))
            cx.issue("mask_bits", chosen, chosen, 0x7fffffff)
            cx.issue("le", chosen, chosen, 0.)
            cx.issue("copy_if", available.rows(slot, 1), zero, chosen)
            for axis in range(3):
                cx.issue("copy_if", selected.rows(index, 1).cols(axis), world.rows(slot, 1).cols(axis), chosen)
            cx.release(chosen)
    for tile in (zero, available, bound):
        cx.release(tile)
    return source, selected


def _commit(cx, velocity, change):
    moving = cx.binary("mask_bits", change, 0x7fffffff)
    for axis in (1, 2):
        cx.issue("copy_if", moving.cols(0), moving.cols(axis), moving.cols(axis))
    cx.issue("add", change, velocity, change)
    for axis in range(3):
        cx.issue("copy_if", velocity.cols(axis), change.cols(axis), moving.cols(0))
    cx.release(moving)
    cx.release(change)


def _apply(cx, body, arm, impulse, active, linear, angular, mass, inertia):
    linear, angular = cx.binary("copy", linear), cx.binary("copy", angular)
    count = linear.shape[0]
    opposite = cx.binary("neg", impulse)
    torques = [_math.emit_cross(cx, arm.cols(3 * side, 3), pair) for side, pair in enumerate((opposite, impulse))]
    for slot in range(body.shape[0]):
        force, moment = cx.temp(count, 3), cx.temp(count, 3)
        selected = cx.temp(count, 1)
        for tile in (force, moment, selected):
            cx.issue("fill", tile, tile, 0.)
        for side, pair in enumerate((opposite, impulse)):
            masks = cx.temp(count, 1)
            for index in range(count):
                row = masks.rows(index, 1)
                cx.issue("offset", row, body.rows(slot, 1).cols(side), -float(index))
            cx.issue("mask_bits", masks, masks, 0x7fffffff)
            cx.issue("le", masks, masks, 0.)
            cx.issue("mul_rows", masks, masks, active.rows(slot, 1))
            cx.issue("copy_if", selected, masks, masks)
            for field, target in ((pair, force), (torques[side], moment)):
                repeated = _repeat(cx, field.rows(slot, 1), count)
                for axis in range(3):
                    cx.issue("copy_if", target.cols(axis), repeated.cols(axis), masks)
                cx.release(repeated)
            cx.release(masks)
        for velocity, delta in ((linear, _math._scale(cx, mass, force)),
                                (angular, _math.emit_mat_vec(cx, inertia, moment))):
            change = _masked(cx, selected, delta)
            cx.release(delta)
            _commit(cx, velocity, change)
        for tile in (force, moment, selected):
            cx.release(tile)
    for tile in (opposite, *torques):
        cx.release(tile)
    return linear, angular


def emit(cx, ids, body, anchor, valid, frame, friction, arm, linear, angular, mass, inertia, timestep, substep,
         enabled, tolerance, old_ids, old_body, old_anchor, old_valid, old_frame, old_impulse, old_timestep):
    """Borrow resident ports; return owned source, seed and both velocity arrays."""
    live = _live(cx, ids, body, anchor, valid, enabled)
    first = cx.binary("le", substep, 0)
    cx.issue("mul_rows", live, live, first)
    cx.release(first)
    world = _math.emit_mat_t_vec(cx, old_frame, old_impulse)
    source, selected = _claim(cx, (ids, body, anchor), live, (old_ids, old_body, old_anchor),
                              old_valid, world, tolerance)
    cx.release(world)
    cx.release(live)
    ratio = emit_div(cx, timestep, old_timestep)
    for axis in range(3):
        cx.issue("mul_rows", selected.cols(axis), selected.cols(axis), ratio)
    cx.release(ratio)
    matched = cx.binary("ge", source, 0.)
    basis = _masked(cx, matched, frame)
    seed = _math.emit_mat_vec(cx, basis, selected)
    cx.release(selected)
    normal = seed.cols(0)
    zero = cx.binary("fill", normal, 0.)
    positive = cx.binary("greater", normal, zero)
    cx.release(zero)
    clipped = cx.select(positive, normal, 0.)
    cx.issue("copy", normal, clipped)
    cx.release(clipped)
    tangent = friction_disk_projection.emit(cx, normal, friction, seed.cols(1, 2), matched)
    cx.release(matched)
    cx.issue("copy", seed.cols(1, 2), tangent)
    cx.release(tangent)
    projected = _math.emit_mat_t_vec(cx, basis, seed)
    cx.release(basis)
    lever = _masked(cx, positive, arm)
    velocities = _apply(cx, body, lever, projected, positive, linear, angular, mass, inertia)
    cx.release(positive)
    cx.release(lever)
    cx.release(projected)
    indices = cx.temp(*source.shape, nl.int32)
    cx.issue("copy", indices, source)
    cx.release(source)
    return indices, seed, *velocities


def build(m=None, G=1, *, nslot=1, nold=None, nbody=2, save=False):
    nold = nslot if nold is None else nold
    if any(type(size) is not int or size < 1 for size in (nslot, nold, nbody)):
        raise ValueError("expected positive slot and body capacities")
    if m is not None:
        return m.cache((__name__, G, nslot, nold, nbody, save),
                       lambda: build(G=G, nslot=nslot, nold=nold, nbody=nbody, save=save))
    cx = _conv.Context(G)
    binding = SAVE if save else BINDING
    widths = dict(body=2, anchor=6, frame=9, impulse=3, arm=6, linear=3, angular=3, inv_inertia=9)
    inputs = []
    for name in binding.reads:
        field = name.removeprefix("old_")
        rows = nold if name.startswith("old_") else nslot
        if field in ("timestep", "substep", "anchor_tol"):
            rows = 1
        if field in ("linear", "angular", "inv_mass", "inv_inertia"):
            rows = nbody
        dtype = nl.int32 if field in ("contact_id", "body", "valid", "enabled", "substep") else nl.float32
        inputs.append(cx.temp(rows, widths.get(field, 1), dtype))
    outputs = tuple(tile.slot for tile in (emit_save if save else emit)(cx, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions["DMA"] = len(inputs) + len(outputs)

    def run(sources):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, tensor in enumerate(sources):
            nisa.dma_copy(dst=slots[index], src=tensor)
        _lower(slots, ops)
        result = []
        for index in outputs:
            target = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=slots[index])
            result.append(target)
        return tuple(result)

    @nki.jit
    def save_kernel(ids, body, anchor, valid, frame, impulse, timestep, enabled):
        return run((ids, body, anchor, valid, frame, impulse, timestep, enabled))

    @nki.jit
    def kernel(ids, body, anchor, valid, frame, friction, arm, linear, angular, mass, inertia, timestep, substep,
               enabled, tolerance, old_ids, old_body, old_anchor, old_valid, old_frame, old_impulse, old_timestep):
        return run((ids, body, anchor, valid, frame, friction, arm, linear, angular, mass, inertia, timestep, substep,
                    enabled, tolerance, old_ids, old_body, old_anchor, old_valid, old_frame, old_impulse, old_timestep))

    types = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in dtypes[:len(inputs)])
    return _conv.Kernel(binding.segment, binding.reads, binding.writes, G, cx.instructions, cx.peak,
                        save_kernel if save else kernel, shapes[:len(inputs)], types)


def _duration(value):
    value = np.asarray(value, np.float32)
    if value.ndim or not np.isfinite(value) or value <= 0:
        raise ValueError("expected a finite positive frame timestep")
    return value


def _ports(contact_id, body, anchor, valid, frame, timestep, enabled):
    if contact_id.dtype.kind not in "iu" or body.dtype.kind not in "iu" or valid.dtype != np.bool_:
        raise ValueError("expected integer identities and boolean validity")
    if frame.dtype != np.float32:
        raise TypeError("expected float32 frame data")
    return SimpleNamespace(nenv=len(valid), contact_id=contact_id, body=body, anchor=anchor, valid=valid,
                           frame=frame, timestep=np.broadcast_to(_duration(timestep), len(valid)),
                           enabled=np.broadcast_to(enabled, valid.shape))


def _run(kernel, data, launch):
    for name in kernel.reads:
        if name.removeprefix("old_") in ("contact_id", "body"):
            values = getattr(data, name)
            if values.min() < -2147483648 or values.max() > 2147483647:
                raise ValueError("identity outside int32 range")
    batches = []
    for args in kernel.batches(data):
        batches.append(kernel.simulate_batch(*args) if launch is None else launch(kernel, *args))
    return [np.concatenate(parts)[:data.nenv] for parts in zip(*batches, strict=True)]


def save_frame_history(contact_id, body, anchor, valid, frame, impulse, timestep, enabled=True, *, launch=None):
    """Replace the cache with the device-filtered full-frame totals."""
    data = _ports(contact_id, body, anchor, valid, frame, timestep, enabled)
    data.impulse = impulse
    if not valid.size:
        return FrameHistory(contact_id.copy(), body.copy(), anchor.copy(), valid.copy(), frame.copy(),
                            impulse.copy(), _duration(timestep))
    outputs = _run(build(nslot=valid.shape[1], save=True), data, launch)
    fields = [out.reshape(src.shape).astype(src.dtype, copy=False) for out, src in
              zip(outputs[:-1], (contact_id, body, anchor, valid, frame, impulse), strict=True)]
    return FrameHistory(*fields, outputs[-1][0].reshape(()))


def tgs_frame_warmstart(contact_id, body, anchor, valid, frame, friction, arm, linear, angular, inv_mass,
                        inv_inertia, timestep, substep, history=None, enabled=True, anchor_tol=0, *, launch=None):
    """Run padded physical batches, using an invalid dummy slot for a cold cache."""
    data = _ports(contact_id, body, anchor, valid, frame, timestep, enabled)
    tolerance = np.asarray(anchor_tol, np.float32)
    if tolerance.ndim or not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("expected a finite nonnegative anchor tolerance")
    if not isinstance(substep, (int, np.integer)) or not 0 <= substep <= np.iinfo(np.int32).max:
        raise ValueError("expected a nonnegative int32 substep")
    if not valid.size:
        return WarmStart(np.empty(valid.shape, int), np.empty((*valid.shape, 3), np.float32),
                         linear.copy(), angular.copy())
    if history is None or not history.valid.shape[1]:
        shape = (data.nenv, 1)
        history = FrameHistory(np.zeros(shape, np.int32), np.zeros((*shape, 2), np.int32),
                               np.zeros((*shape, 2, 3), np.float32), np.zeros(shape, bool),
                               np.zeros((*shape, 3, 3), np.float32), np.zeros((*shape, 3), np.float32),
                               np.array(1, np.float32))
    for name, value in zip(_OLD, history, strict=True):
        setattr(data, name, value)
    data.old_timestep = np.broadcast_to(_duration(history.timestep), data.nenv)
    data.substep = np.broadcast_to(substep, data.nenv)
    data.anchor_tol = np.broadcast_to(tolerance, data.nenv)
    data.friction = np.broadcast_to(friction, valid.shape)
    data.arm, data.linear, data.angular = arm, linear, angular
    data.inv_mass, data.inv_inertia = inv_mass, inv_inertia
    kernel = build(nslot=valid.shape[1], nold=history.valid.shape[1], nbody=linear.shape[1])
    source, impulse, velocity, spin = _run(kernel, data, launch)
    return WarmStart(source.reshape(valid.shape).astype(int), impulse.reshape(*valid.shape, 3),
                     velocity.reshape(linear.shape), spin.reshape(angular.shape))
