"""Apply a signed TGS impulse increment to two standalone rigid-body ports."""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.types import Binding

BINDING = Binding("tgs_apply_normal_impulse",
                  ("linear", "angular", "inv_mass", "inv_inertia", "arm", "normal", "delta_impulse", "valid"),
                  ("linear", "angular"))


def _masked(cx, mask, source):
    result = cx.binary("fill", source, 0.)
    for col in range(source.shape[1]):
        cx.issue("copy_if", result.cols(col), source.cols(col), mask)
    return result


def emit(cx, linear, angular, inv_mass, inv_inertia, arm, normal, delta_impulse, valid):
    """Borrow side-major contact tiles and return two owned six-column velocity tiles."""
    delta = cx.select(valid, delta_impulse, 0.)
    active = cx.binary("mask_bits", delta, 0x7fffffff)
    impulse = _masked(cx, active, normal)
    for col in range(3):
        cx.issue("mul", impulse.cols(col), impulse.cols(col), delta)
    cx.release(delta)
    next_linear = cx.binary("copy", linear)
    next_angular = cx.binary("copy", angular)
    for side in range(2):
        mass = _masked(cx, active, inv_mass.cols(side))
        inertia = _masked(cx, active, inv_inertia.cols(9 * side, 9))
        mobile = cx.binary("mask_bits", mass, 0x7fffffff)
        magnitude = cx.binary("mask_bits", inertia, 0x7fffffff)
        for col in range(9):
            cx.issue("copy_if", mobile, active, magnitude.cols(col))
        cx.release(magnitude)

        offset = 3 * side
        pair = _masked(cx, mobile, impulse)
        if side == 0:
            cx.issue("neg", pair, pair)
        velocity = _math.emit_scale_add(cx, linear.cols(offset, 3), mass, pair)
        cx.release(mass)
        lever = _masked(cx, mobile, arm.cols(offset, 3))
        torque = _math.emit_cross(cx, lever, pair)
        cx.release(lever)
        cx.release(pair)
        spin = _math.emit_mat_vec(cx, inertia, torque)
        cx.release(inertia)
        cx.release(torque)
        cx.issue("add", spin, angular.cols(offset, 3), spin)
        for col in range(3):
            cx.issue("copy_if", next_linear.cols(offset + col), velocity.cols(col), mobile)
            cx.issue("copy_if", next_angular.cols(offset + col), spin.cols(col), mobile)
        cx.release(velocity)
        cx.release(spin)
        cx.release(mobile)
    cx.release(impulse)
    cx.release(active)
    return next_linear, next_angular


def build(m=None, G=1, *, nslot=1):
    if type(nslot) is not int or nslot < 1:
        raise ValueError("nslot must be a positive integer")
    if m is not None:
        return m.cache((__name__, G, nslot), lambda: build(G=G, nslot=nslot))
    cx = _conv.Context(G)
    inputs = [cx.temp(nslot, width) for width in (6, 6, 2, 18, 6, 3, 1)]
    inputs.append(cx.temp(nslot, 1, nl.int32))
    outputs = tuple(tile.slot for tile in emit(cx, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions["DMA"] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(linear, angular, inv_mass, inv_inertia, arm, normal, delta_impulse, valid):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        sources = (linear, angular, inv_mass, inv_inertia, arm, normal, delta_impulse, valid)
        for index, source in enumerate(sources):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            target = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=slots[index])
            result.append(target)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)], (np.float32,) * 7 + (np.int32,))


def tgs_apply_normal_impulse(linear, angular, inv_mass, inv_inertia, arm, normal, delta_impulse, valid):
    """Simulate reference-shaped arrays, removing only the physical batch padding."""
    nenv, nslot = valid.shape
    if not nenv or not nslot:
        return linear.copy(), angular.copy()
    data = SimpleNamespace(nenv=nenv, linear=linear, angular=angular, inv_mass=inv_mass, inv_inertia=inv_inertia,
                           arm=arm, normal=normal, delta_impulse=delta_impulse, valid=valid)
    kernel = build(nslot=nslot)
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    return tuple(np.concatenate(parts).reshape(-1, nslot, 2, 3)[:nenv] for parts in zip(*batches, strict=True))
