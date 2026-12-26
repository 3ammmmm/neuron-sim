"""Fixed-normal Coulomb disk projection on standalone tensor ports."""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding("friction_disk_projection", ("normal_impulse", "friction", "trial", "valid"), ("projected",))


def _square_scale(cx, radius, components):
    """Apply a common power of two before squaring very large or small inputs."""
    largest = cx.binary("copy", radius)
    for component in components:
        magnitude = cx.binary("abs", component)
        larger = cx.binary("greater", magnitude, largest)
        cx.issue("copy_if", largest, magnitude, larger)
        cx.release(larger)
        cx.release(magnitude)
    small = cx.binary("lt", largest, 2.**-60)
    large = cx.binary("ge", largest, 2.**60)
    cx.release(largest)
    factor = cx.binary("fill", radius, 1.)
    constant = cx.binary("fill", radius, 2.**96)
    cx.issue("copy_if", factor, constant, small)
    cx.issue("fill", constant, constant, 2.**-80)
    cx.issue("copy_if", factor, constant, large)
    for tile in (small, large, constant):
        cx.release(tile)
    return factor


def emit(cx, normal_impulse, friction, trial, valid):
    """Borrow one row per constraint and return an owned two-column tile."""
    product = cx.binary("mul", normal_impulse, friction)
    radius = cx.select(valid, product, 0.)
    cx.release(product)
    zero = cx.binary("fill", radius, 0.)
    active = cx.binary("greater", radius, zero)
    cx.release(zero)
    components = [cx.select(active, trial.cols(axis), 0.) for axis in range(2)]
    cx.release(active)

    factor = _square_scale(cx, radius, components)
    cx.issue("mul", radius, radius, factor)
    squares = [cx.binary("mul", component, factor) for component in components]
    cx.release(factor)
    for square in squares:
        cx.issue("mul", square, square, square)
    length_sq = cx.binary("add", *squares)
    for square in squares:
        cx.release(square)
    radius_sq = cx.binary("mul", radius, radius)
    outside = cx.binary("greater", length_sq, radius_sq)
    cx.release(radius_sq)
    safe = cx.select(outside, length_sq, 1.)
    cx.release(length_sq)
    inverse = emit_rsqrt(cx, safe)
    cx.release(safe)
    cx.issue("mul", inverse, inverse, radius)
    cx.release(radius)
    scale = cx.select(outside, inverse, 1.)
    cx.release(inverse)
    cx.release(outside)
    result = cx.temp(*trial.shape)
    for axis, component in enumerate(components):
        cx.issue("mul", result.cols(axis), component, scale)
        cx.release(component)
    cx.release(scale)
    return result


def build(m=None, G=1, *, nslot=1):
    if m is not None:
        return m.cache((__name__, G, nslot), lambda: build(G=G, nslot=nslot))
    if type(nslot) is not int or nslot < 1:
        raise ValueError("nslot must be a positive integer")
    cx = _conv.Context(G)
    inputs = [cx.temp(nslot, width) for width in (1, 1, 2)]
    inputs.append(cx.temp(nslot, 1, nl.int32))
    output = emit(cx, *inputs).slot
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions["DMA"] = len(inputs) + 1

    @nki.jit
    def kernel(normal_impulse, friction, trial, valid):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((normal_impulse, friction, trial, valid)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        projected = nl.ndarray(shapes[output], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=projected, src=slots[output])
        return projected

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)], (np.float32,) * 3 + (np.int32,))


def friction_disk_projection(normal_impulse, friction, trial, valid):
    """Simulate reference-shaped arrays, padding only the environment axis."""
    nenv, nslot = valid.shape
    if not nenv or not nslot:
        return np.empty((nenv, nslot, 2), np.float32)
    data = SimpleNamespace(nenv=nenv, normal_impulse=normal_impulse, friction=friction, trial=trial, valid=valid)
    kernel = build(nslot=nslot)
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    return np.concatenate(batches).reshape(-1, nslot, 2)[:nenv]
