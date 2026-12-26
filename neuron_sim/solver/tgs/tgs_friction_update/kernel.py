"""Coupled TGS tangential impulse update on resident contact tiles."""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.tgs.friction_disk_projection import kernel as friction_disk_projection
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding

BINDING = Binding("tgs_friction_update",
                  ("tangent_velocity", "response", "old_impulse", "normal_impulse", "friction", "valid"),
                  ("accumulated", "delta", "active"))


def _difference(cx, left, right, other_left, other_right):
    result = cx.binary("mul", left, right)
    other = cx.binary("mul", other_left, other_right)
    cx.issue("sub", result, result, other)
    cx.release(other)
    return result


def emit(cx, tangent_velocity, response, old_impulse, normal_impulse, friction, valid):
    """Borrow row-major response and contact tiles; return three owned tiles."""
    first, cross, second = [cx.select(valid, response.cols(index), 0.) for index in (0, 1, 3)]
    determinant = _difference(cx, first, second, cross, cross)
    zero = cx.binary("fill", determinant, 0.)
    active = cx.temp(*valid.shape, nl.int32)
    positive = cx.binary("greater", first, zero)
    nonsingular = cx.binary("greater", determinant, zero)
    cx.issue("mul", active, positive, nonsingular)
    cx.release(positive)
    cx.release(nonsingular)

    normal = cx.select(active, normal_impulse, 0.)
    coefficient = cx.select(active, friction, 0.)
    solve = cx.binary("greater", normal, zero)
    rough = cx.binary("greater", coefficient, zero)
    cx.issue("mul", solve, solve, rough)
    cx.release(rough)
    cx.release(zero)
    inverse = emit_recip_or(cx, determinant, solve, 0.)
    cx.release(determinant)
    speeds = [cx.select(solve, tangent_velocity.cols(axis), 0.) for axis in range(2)]
    cx.release(solve)
    previous = cx.temp(*old_impulse.shape)
    cx.issue("fill", previous, previous, 0.)
    trial = cx.temp(*previous.shape)
    for axis, diagonal in enumerate((second, first)):
        cx.issue("copy_if", previous.cols(axis), old_impulse.cols(axis), valid)
        correction = _difference(cx, cross, speeds[1 - axis], diagonal, speeds[axis])
        cx.issue("mul", correction, correction, inverse)
        cx.issue("add", trial.cols(axis), previous.cols(axis), correction)
        cx.release(correction)
    for tile in (first, cross, second, inverse, *speeds):
        cx.release(tile)

    projected = friction_disk_projection.emit(cx, normal, coefficient, trial, active)
    for tile in (normal, coefficient, trial):
        cx.release(tile)
    accumulated = cx.binary("copy", previous)
    for axis in range(2):
        cx.issue("copy_if", accumulated.cols(axis), projected.cols(axis), active)
    cx.release(projected)
    delta = cx.binary("sub", accumulated, previous)
    cx.release(previous)
    return accumulated, delta, active


def build(m=None, G=1, *, nslot=1):
    if m is not None:
        return m.cache((__name__, G, nslot), lambda: build(G=G, nslot=nslot))
    if type(nslot) is not int or nslot < 1:
        raise ValueError("nslot must be a positive integer")
    cx = _conv.Context(G)
    inputs = [cx.temp(nslot, width) for width in (2, 4, 2, 1, 1)]
    inputs.append(cx.temp(nslot, 1, nl.int32))
    outputs = tuple(tile.slot for tile in emit(cx, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions["DMA"] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(tangent_velocity, response, old_impulse, normal_impulse, friction, valid):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((tangent_velocity, response, old_impulse, normal_impulse, friction, valid)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            target = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=slots[index])
            result.append(target)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)], (np.float32,) * 5 + (np.int32,))


def tgs_friction_update(tangent_velocity, response, old_impulse, normal_impulse, friction, valid):
    """Run the standalone NKI simulator on host-shaped contact arrays."""
    nenv, nslot = valid.shape
    if not nenv or not nslot:
        return (np.empty_like(old_impulse, np.float32), np.empty_like(old_impulse, np.float32),
                np.empty(valid.shape, bool))
    data = SimpleNamespace(nenv=nenv, tangent_velocity=tangent_velocity, response=response, old_impulse=old_impulse,
                           normal_impulse=normal_impulse, friction=friction, valid=valid)
    kernel = build(nslot=nslot)
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    accumulated, delta, active = [np.concatenate(parts).reshape(-1, nslot, width)[:nenv]
                                  for parts, width in zip(zip(*batches, strict=True), (2, 2, 1), strict=True)]
    return accumulated, delta, active[..., 0].astype(bool)
