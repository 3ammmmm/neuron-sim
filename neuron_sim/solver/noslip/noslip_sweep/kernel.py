"""Fixed-count sequential friction sweeps on standalone contact tensors."""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.tgs.friction_disk_projection import kernel as friction_disk_projection
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding("noslip_sweep", ("qvel", "normal_impulse", "jacobian", "response", "friction",
                                   "tangent_impulse", "valid"), ("delta_impulse", "tangent_impulse", "qvel", "active"))


def _factor(cx, jacobian, response, valid, nv, zero):
    """Form the lower triangle of J R across all contacts, then factor once."""
    def entry(row, column):
        total = cx.binary("copy", zero)
        for dof in range(nv):
            term = cx.binary("mul", jacobian.cols(row * nv + dof), response.cols(2 * dof + column))
            cx.issue("add", total, total, term)
            cx.release(term)
        return total

    first, cross, last = entry(0, 0), entry(1, 0), entry(1, 1)
    product = cx.binary("mul", first, last)
    square = cx.binary("mul", cross, cross)
    determinant = cx.binary("sub", product, square)
    positive = cx.binary("greater", determinant, zero)
    usable = cx.select(valid, positive, 0.)
    for tile in (product, square, determinant, positive):
        cx.release(tile)

    def inverse_root(pivot):
        good = cx.binary("greater", pivot, zero)
        cx.issue("mul", usable, usable, good)
        cx.release(good)
        safe = cx.select(usable, pivot, 1.)
        inverse = emit_rsqrt(cx, safe)
        cx.release(safe)
        cx.release(pivot)
        return inverse

    inv_first = inverse_root(first)
    cx.issue("mul", cross, cross, inv_first)
    square = cx.binary("mul", cross, cross)
    cx.issue("sub", last, last, square)
    cx.release(square)
    inv_last = inverse_root(last)
    return usable, inv_first, cross, inv_last


def _trial(cx, velocity, rows, old, factors):
    inv_first, cross, inv_last = factors
    trial = cx.temp(1, 2)
    for axis in range(2):
        width = velocity.shape[1]
        terms = cx.binary("mul", rows.cols(axis * width, width), velocity)
        cx.issue("sum_cols", trial.cols(axis), terms)
        cx.release(terms)
    first, last = trial.cols(0), trial.cols(1)
    cx.issue("mul", first, first, inv_first)
    term = cx.binary("mul", cross, first)
    cx.issue("sub", last, last, term)
    cx.issue("mul", last, last, inv_last)
    cx.issue("mul", last, last, inv_last)
    cx.issue("mul", term, cross, last)
    cx.issue("sub", first, first, term)
    cx.release(term)
    cx.issue("mul", first, first, inv_first)
    cx.issue("sub", trial, old, trial)
    return trial


def emit(cx, qvel, normal_impulse, jacobian, response, friction, tangent_impulse, valid, iterations):
    """Borrow the inputs and return four owned tiles in binding order."""
    nslot, nv = valid.shape[0], qvel.shape[1]
    zero = cx.binary("fill", normal_impulse, 0.)
    usable, *factors = _factor(cx, jacobian, response, valid, nv, zero)
    seed = cx.temp(nslot, 2)
    cx.issue("fill", seed, seed, 0.)
    for axis in range(2):
        cx.issue("copy_if", seed.cols(axis), tangent_impulse.cols(axis), usable)
    impulse = cx.binary("copy", seed)
    velocity = cx.binary("copy", qvel)
    active = cx.temp(nslot, 1, nl.int32)
    cx.issue("fill", active, active, 0)
    if iterations:
        loaded = cx.binary("greater", normal_impulse, zero)
        rough = cx.binary("greater", friction, zero)
        cx.issue("mul", loaded, loaded, rough)
        cx.issue("mul", loaded, loaded, usable)
        cx.issue("copy_if", active, valid, loaded)
        cx.release(loaded)
        cx.release(rough)
    cx.release(zero)
    for _ in range(iterations):
        for slot in range(nslot):
            old = impulse.rows(slot, 1)
            trial = _trial(cx, velocity, jacobian.rows(slot, 1), old, [tile.rows(slot, 1) for tile in factors])
            projected = friction_disk_projection.emit(cx, normal_impulse.rows(slot, 1), friction.rows(slot, 1),
                                                      trial, active.rows(slot, 1))
            cx.release(trial)
            delta = cx.binary("sub", projected, old)
            cx.issue("copy", old, projected)
            cx.release(projected)
            columns = response.rows(slot, 1)
            for dof in range(nv):
                terms = cx.binary("mul", columns.cols(2 * dof, 2), delta)
                change = cx.binary("add", terms.cols(0), terms.cols(1))
                cx.release(terms)
                speed = velocity.cols(dof)
                cx.issue("add", change, speed, change)
                cx.issue("copy_if", speed, change, usable.rows(slot, 1))
                cx.release(change)
            cx.release(delta)
    for tile in (*factors, usable):
        cx.release(tile)
    net = cx.binary("sub", impulse, seed)
    cx.release(seed)
    return net, impulse, velocity, active


def build(m=None, G=1, *, nv=None, nslot=1, iterations=1):
    if nv is None:
        nv = m.nv if m is not None else 2
    if m is not None:
        return m.cache((__name__, G, nv, nslot, iterations),
                       lambda: build(G=G, nv=nv, nslot=nslot, iterations=iterations))
    if type(iterations) is not int or iterations < 0:
        raise ValueError("iterations must be a nonnegative integer")
    if any(type(size) is not int or size < 1 for size in (nv, nslot)):
        raise ValueError("nv and nslot must be positive integers")
    cx = _conv.Context(G)
    inputs = [cx.temp(1, nv), *(cx.temp(nslot, width) for width in (1, 2 * nv, 2 * nv, 1, 2)),
              cx.temp(nslot, 1, nl.int32)]
    outputs = tuple(tile.slot for tile in emit(cx, *inputs, iterations))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions["DMA"] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(qvel, normal_impulse, jacobian, response, friction, tangent_impulse, valid):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((qvel, normal_impulse, jacobian, response, friction, tangent_impulse, valid)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        result = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm) for index in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=slots[slot])
        return result[0], result[1], result[2], result[3]

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)], (np.float32,) * 6 + (np.int32,))


def noslip_sweep(qvel, normal_impulse, jacobian, response, friction, tangent_impulse, valid, iterations):
    """Simulate float32 standalone arrays with environment padding only."""
    nenv, nslot = valid.shape
    real_inputs = qvel, normal_impulse, jacobian, response, friction, tangent_impulse
    if any(array.dtype != np.float32 for array in real_inputs):
        raise TypeError("kernel simulation requires float32 inputs")
    if iterations < 0:
        raise ValueError("iterations must be nonnegative")
    if not nenv or not nslot:
        return tangent_impulse.copy(), tangent_impulse.copy(), qvel.copy(), valid.copy()
    kernel = build(nv=qvel.shape[1], nslot=nslot, iterations=iterations)
    data = SimpleNamespace(nenv=nenv, qvel=qvel, normal_impulse=normal_impulse, jacobian=jacobian, response=response,
                           friction=friction, tangent_impulse=tangent_impulse, valid=valid)
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    templates = tangent_impulse, tangent_impulse, qvel, valid
    return tuple(np.concatenate(parts)[:nenv].reshape(template.shape).astype(template.dtype, copy=False)
                 for parts, template in zip(zip(*batches, strict=True), templates, strict=True))
