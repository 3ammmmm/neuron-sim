"""Two-sided TGS normal response on standalone contact tensor ports."""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding

BINDING = Binding("tgs_normal_mass", ("anchor", "com", "inv_mass", "inv_inertia", "normal", "valid"),
                  ("response", "mass"))


def emit(cx, anchor, com, inv_mass, inv_inertia, normal, valid):
    """Borrow one row per contact, with side-major columns; return two owned scalar tiles."""
    sides = []
    for side in range(2):
        arm = cx.binary("sub", anchor.cols(3 * side, 3), com.cols(3 * side, 3))
        torque = _math.emit_cross(cx, arm, normal)
        cx.release(arm)
        angular = _math.emit_mat_vec(cx, inv_inertia.cols(9 * side, 9), torque)
        contribution = _math.emit_dot3(cx, torque, angular)
        cx.release(angular)
        cx.release(torque)
        cx.issue("add", contribution, contribution, inv_mass.cols(side))
        sides.append(contribution)

    total = cx.binary("add", *sides)
    for side_response in sides:
        cx.release(side_response)
    response = cx.select(valid, total, 0.)
    cx.release(total)
    zero = cx.binary("fill", response, 0.)
    positive = cx.binary("greater", response, zero)
    cx.release(zero)
    mass = emit_recip_or(cx, response, positive, 0.)
    cx.release(positive)
    return response, mass


def build(m=None, G=1, *, nslot=1):
    if m is not None:
        return m.cache((__name__, G, nslot), lambda: build(G=G, nslot=nslot))
    if type(nslot) is not int or nslot < 1:
        raise ValueError("nslot must be a positive integer")
    cx = _conv.Context(G)
    inputs = [cx.temp(nslot, width) for width in (6, 6, 2, 18, 3)]
    inputs.append(cx.temp(nslot, 1, nl.int32))
    outputs = tuple(tile.slot for tile in emit(cx, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions["DMA"] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(anchor, com, inv_mass, inv_inertia, normal, valid):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((anchor, com, inv_mass, inv_inertia, normal, valid)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            target = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=slots[index])
            result.append(target)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)], (np.float32,) * 5 + (np.int32,))


def tgs_normal_mass(anchor, com, inv_mass, inv_inertia, normal, valid):
    """Simulate the reference arrays, padding only the environment axis."""
    nenv, nslot = valid.shape
    if not nenv or not nslot:
        return np.empty(valid.shape, np.float32), np.empty(valid.shape, np.float32)
    data = SimpleNamespace(nenv=nenv, anchor=anchor, com=com, inv_mass=inv_mass, inv_inertia=inv_inertia,
                           normal=normal, valid=valid)
    kernel = build(nslot=nslot)
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    return tuple(np.concatenate(parts).reshape(-1, nslot)[:nenv] for parts in zip(*batches, strict=True))
