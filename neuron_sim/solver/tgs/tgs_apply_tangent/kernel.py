"""Commit a two-axis TGS increment and project the updated contact velocity."""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.solver.tgs.tgs_apply_normal_impulse.kernel import _masked
from neuron_sim.types import Binding

BINDING = Binding("tgs_apply_tangent",
                  ("linear", "angular", "inv_mass", "inv_inertia", "arm", "tangent", "delta_impulse", "valid"),
                  ("linear", "angular", "speed"))


def _commit(cx, state, change):
    updated = cx.binary("add", state, change)
    magnitude = cx.binary("mask_bits", change, 0x7fffffff)
    cx.issue("copy_if", state, updated, magnitude)
    cx.release(magnitude)
    cx.release(updated)
    cx.release(change)


def emit(cx, linear, angular, inv_mass, inv_inertia, arm, tangent, delta_impulse, valid):
    """Borrow contact tiles; return owned side-major velocities and two tangent speeds."""
    basis = _masked(cx, valid, tangent)
    delta = _masked(cx, valid, delta_impulse)
    bits = cx.binary("mask_bits", delta, 0x7fffffff)
    active = bits.cols(0)
    cx.issue("copy_if", active, bits.cols(1), bits.cols(1))
    impulse = _masked(cx, active, basis.cols(0, 3))
    for axis in range(3):
        cx.issue("mul", impulse.cols(axis), impulse.cols(axis), delta.cols(0))
    second = _masked(cx, active, basis.cols(3, 3))
    world = _math.emit_scale_add(cx, impulse, delta.cols(1), second)
    cx.release(impulse)
    cx.release(second)
    cx.release(delta)

    velocity = cx.binary("copy", linear)
    spin = cx.binary("copy", angular)
    points = []
    for side in range(2):
        offset = 3 * side
        translation = velocity.cols(offset, 3)
        rotation = spin.cols(offset, 3)
        pair = cx.binary("neg", world) if side == 0 else world
        mass = cx.select(active, inv_mass.cols(side), 0.)
        change = cx.temp(*pair.shape)
        for axis in range(3):
            cx.issue("mul", change.cols(axis), mass, pair.cols(axis))
        cx.release(mass)
        _commit(cx, translation, change)
        lever = _masked(cx, active, arm.cols(offset, 3))
        torque = _math.emit_cross(cx, lever, pair)
        cx.release(lever)
        cx.release(pair)
        inertia = _masked(cx, active, inv_inertia.cols(9 * side, 9))
        _commit(cx, rotation, _math.emit_mat_vec(cx, inertia, torque))
        cx.release(inertia)
        cx.release(torque)

        radius = _masked(cx, valid, arm.cols(offset, 3))
        omega = _masked(cx, valid, rotation)
        point = _math.emit_cross(cx, omega, radius)
        cx.release(omega)
        cx.release(radius)
        motion = _masked(cx, valid, translation)
        cx.issue("add", point, motion, point)
        cx.release(motion)
        points.append(point)
    cx.release(bits)
    first, relative = points
    cx.issue("sub", relative, relative, first)
    cx.release(first)
    speed = cx.temp(valid.shape[0], 2)
    for row in range(2):
        component = _math.emit_dot3(cx, basis.cols(3 * row, 3), relative)
        cx.issue("copy", speed.cols(row), component)
        cx.release(component)
    cx.release(relative)
    cx.release(basis)
    return velocity, spin, speed


def build(m=None, G=1, *, nslot=1):
    if type(nslot) is not int or nslot < 1:
        raise ValueError("nslot must be a positive integer")
    if m is not None:
        return m.cache((__name__, G, nslot), lambda: build(G=G, nslot=nslot))
    cx = _conv.Context(G)
    inputs = [cx.temp(nslot, width) for width in (6, 6, 2, 18, 6, 6, 2)]
    inputs.append(cx.temp(nslot, 1, nl.int32))
    outputs = tuple(tile.slot for tile in emit(cx, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions["DMA"] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(linear, angular, inv_mass, inv_inertia, arm, tangent, delta_impulse, valid):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        fields = (linear, angular, inv_mass, inv_inertia, arm, tangent, delta_impulse, valid)
        for index, field in enumerate(fields):
            nisa.dma_copy(dst=slots[index], src=field)
        _conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            target = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=slots[index])
            result.append(target)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)], (np.float32,) * 7 + (np.int32,))


def tgs_apply_tangent(linear, angular, inv_mass, inv_inertia, arm, tangent, delta_impulse, valid, *, G=1):
    """Simulate standalone reference-shaped arrays, stripping only physical padding."""
    fields = linear, angular, inv_mass, inv_inertia, arm, tangent, delta_impulse, valid
    if any(field.dtype != np.float32 for field in fields[:-1]) or valid.dtype != np.bool_:
        raise TypeError("expected float32 fields and boolean valid")
    nenv, nslot = valid.shape
    if not nenv or not nslot:
        return linear.copy(), angular.copy(), np.zeros_like(delta_impulse)
    kernel = build(G=G, nslot=nslot)
    data = SimpleNamespace(nenv=nenv, **dict(zip(kernel.reads, fields, strict=True)))
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    return tuple(np.concatenate(parts).reshape(-1, *field.shape[1:])[:nenv]
                 for parts, field in zip(zip(*batches, strict=True), (linear, angular, delta_impulse), strict=True))
