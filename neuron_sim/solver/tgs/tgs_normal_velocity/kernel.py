"""Standalone NKI contact speed with the reference world-frame convention."""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.types import Binding

BINDING = Binding("tgs_normal_velocity", ("linear", "angular", "arm", "normal", "valid"), ("velocity",))


def _masked_vector(cx, vector, valid):
    result = cx.temp(*vector.shape)
    cx.issue("fill", result, result, 0.)
    for axis in range(3):
        cx.issue("copy_if", result.cols(axis), vector.cols(axis), valid)
    return result


def emit(cx, linear, angular, arm, normal, valid):
    """Borrow side-major contact tiles and return an owned scalar tile, positive separating."""
    points = []
    for offset in (0, 3):
        spin = _masked_vector(cx, angular.cols(offset, 3), valid)
        radius = _masked_vector(cx, arm.cols(offset, 3), valid)
        point = _math.emit_cross(cx, spin, radius)
        cx.release(spin)
        cx.release(radius)
        translation = _masked_vector(cx, linear.cols(offset, 3), valid)
        cx.issue("add", point, translation, point)
        cx.release(translation)
        points.append(point)

    first, relative = points
    cx.issue("sub", relative, relative, first)
    cx.release(first)
    direction = _masked_vector(cx, normal, valid)
    velocity = _math.emit_dot3(cx, relative, direction)
    cx.release(direction)
    cx.release(relative)
    return velocity


def build(nslot, G=1):
    """Specialize only the contact capacity and physical batch width."""
    if nslot < 1:
        raise ValueError("expected a positive slot count")
    cx = _conv.Context(G)
    inputs = [cx.temp(nslot, width) for width in (6, 6, 6, 3)]
    inputs.append(cx.temp(nslot, 1, nl.int32))
    port = emit(cx, *inputs).slot
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions["DMA"] = len(inputs) + 1
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f"{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}")

    @nki.jit
    def kernel(linear, angular, arm, normal, valid):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, field in enumerate((linear, angular, arm, normal, valid)):
            nisa.dma_copy(dst=slots[index], src=field)
        _conv.execute_ops(slots, ops)
        output = nl.ndarray(shapes[port], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=slots[port])
        return output

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], (np.float32,) * 4 + (np.int32,))


def tgs_normal_velocity(linear, angular, arm, normal, valid, *, G=1):
    """Simulate the reference arrays with one contact row per slot and two xyz triples per pair."""
    fields = linear, angular, arm, normal, valid
    if any(field.dtype != np.float32 for field in fields[:-1]) or valid.dtype != np.bool_:
        raise TypeError("expected float32 motion and geometry and boolean valid")
    nenv, nslot = valid.shape
    if any(field.shape != (*valid.shape, 2, 3) for field in fields[:3]) or normal.shape != (*valid.shape, 3):
        raise ValueError("expected paired xyz vectors and one normal per contact")
    if not nenv or not nslot:
        return np.empty(valid.shape, np.float32)
    kernel = build(nslot, G)
    data = SimpleNamespace(nenv=nenv, **dict(zip(kernel.reads, fields, strict=True)))
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    return np.concatenate(batches).reshape(-1, nslot)[:nenv]
