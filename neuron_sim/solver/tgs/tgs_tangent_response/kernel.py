"""Two-axis TGS impulse response on standalone contact tiles."""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.types import Binding

BINDING = Binding("tgs_tangent_response", ("inv_mass", "inv_inertia", "arm", "tangent", "valid"),
                  ("response", "active"))


def _masked(cx, source, predicate):
    result = cx.binary("fill", source, 0.)
    for col in range(source.shape[1]):
        cx.issue("copy_if", result.cols(col), source.cols(col), predicate)
    return result


def emit(cx, inv_mass, inv_inertia, arm, tangent, valid):
    """Borrow side-major inputs; return owned row-major response and int32 active tiles."""
    rows = valid.shape[0]
    active = cx.temp(rows, 1, nl.int32)
    cx.issue("fill", active, active, 0)
    mobile = []
    for side in range(2):
        moving = cx.temp(rows, 1, nl.int32)
        cx.issue("fill", moving, moving, 0)
        for field in (inv_mass.cols(side), inv_inertia.cols(9 * side, 9)):
            magnitude = cx.binary("mask_bits", field, 0x7fffffff)
            for col in range(field.shape[1]):
                cx.issue("copy_if", moving, valid, magnitude.cols(col))
            cx.release(magnitude)
        cx.issue("copy_if", active, valid, moving)
        mobile.append(moving)

    axes = _masked(cx, tangent, active)
    response = cx.temp(rows, 4)
    for side, moving in enumerate(mobile):
        lever = _masked(cx, arm.cols(3 * side, 3), moving)
        inertia = _masked(cx, inv_inertia.cols(9 * side, 9), moving)
        cx.release(moving)
        torques = [_math.emit_cross(cx, lever, axes.cols(3 * axis, 3)) for axis in range(2)]
        cx.release(lever)
        for row, torque in enumerate(torques):
            spin = _math.emit_mat_t_vec(cx, inertia, torque)
            for col, direction in enumerate(torques):
                term = _math.emit_dot3(cx, spin, direction)
                target = response.cols(2 * row + col)
                if side == 0:
                    cx.issue("copy", target, term)
                else:
                    cx.issue("add", target, target, term)
                cx.release(term)
            cx.release(spin)
        for torque in torques:
            cx.release(torque)
        cx.release(inertia)
    cx.release(axes)

    mass = _masked(cx, inv_mass, active)
    linear = cx.binary("add", mass.cols(0), mass.cols(1))
    cx.release(mass)
    off_diagonal = cx.binary("scale", linear, 0.)
    for col, contribution in enumerate((linear, off_diagonal, off_diagonal, linear)):
        target = response.cols(col)
        cx.issue("add", target, contribution, target)
    cx.release(off_diagonal)
    cx.release(linear)
    return response, active


def build(m=None, G=1, *, nslot=1):
    if type(nslot) is not int or nslot < 1:
        raise ValueError("nslot must be a positive integer")
    if m is not None:
        return m.cache((__name__, G, nslot), lambda: build(G=G, nslot=nslot))
    cx = _conv.Context(G)
    inputs = [cx.temp(nslot, width) for width in (2, 18, 6, 6)]
    inputs.append(cx.temp(nslot, 1, nl.int32))
    outputs = tuple(tile.slot for tile in emit(cx, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions["DMA"] = len(inputs) + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f"{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}")

    @nki.jit
    def kernel(inv_mass, inv_inertia, arm, tangent, valid):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((inv_mass, inv_inertia, arm, tangent, valid)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            target = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=slots[index])
            result.append(target)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], (np.float32,) * 4 + (np.int32,))


def tgs_tangent_response(inv_mass, inv_inertia, arm, tangent, valid, *, G=1):
    """Run the reference arrays through physical batches and strip padding."""
    nenv, nslot = valid.shape
    if not nenv or not nslot:
        return np.empty((*valid.shape, 2, 2), np.float32), np.empty(valid.shape, bool)
    kernel = build(G=G, nslot=nslot)
    data = SimpleNamespace(nenv=nenv, inv_mass=inv_mass, inv_inertia=inv_inertia, arm=arm, tangent=tangent, valid=valid)
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    response, active = zip(*batches, strict=True)
    return (np.concatenate(response).reshape(-1, nslot, 2, 2)[:nenv],
            np.concatenate(active).reshape(-1, nslot)[:nenv].astype(bool))
