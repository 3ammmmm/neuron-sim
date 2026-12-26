"""Unilateral TGS normal impulse update on standalone contact ports."""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

BINDING = Binding("tgs_normal_impulse",
                  ("normal_velocity", "target_velocity", "effective_mass", "old_impulse", "valid"),
                  ("accumulated", "change"))


def emit(cx, normal_velocity, target_velocity, effective_mass, old_impulse, valid):
    """Borrow scalar contact tiles and return owned accumulated and signed change tiles."""
    zero = cx.binary("fill", effective_mass, 0.)
    positive = cx.binary("greater", effective_mass, zero)
    active = cx.select(valid, positive, 0.)
    cx.release(positive)
    cx.release(zero)
    target = cx.select(active, target_velocity, 0.)
    current = cx.select(active, normal_velocity, 0.)
    difference = cx.binary("sub", target, current)
    cx.release(target)
    cx.release(current)
    mass = cx.select(active, effective_mass, 0.)
    cx.release(active)
    trial = cx.binary("mul", mass, difference)
    cx.release(difference)
    cx.release(mass)

    previous = cx.select(valid, old_impulse, 0.)
    candidate = cx.binary("add", previous, trial)
    cx.release(trial)
    # Clamp only values that are really negative, so a NaN stays NaN as in np.maximum.
    negative = cx.binary("lt", candidate, 0.)
    zero = cx.binary("fill", candidate, 0.)
    accumulated = cx.select(negative, zero, candidate)
    cx.release(zero)
    cx.release(negative)
    cx.release(candidate)
    change = cx.binary("sub", accumulated, previous)
    cx.release(previous)
    return accumulated, change


def build(m=None, G=1, *, nslot=1):
    if m is not None:
        return m.cache((__name__, G, nslot), lambda: build(G=G, nslot=nslot))
    if type(nslot) is not int or nslot < 1:
        raise ValueError("nslot must be a positive integer")
    cx = _conv.Context(G)
    inputs = [cx.temp(nslot, 1) for _ in range(4)]
    inputs.append(cx.temp(nslot, 1, nl.int32))
    outputs = tuple(tile.slot for tile in emit(cx, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions["DMA"] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(normal_velocity, target_velocity, effective_mass, old_impulse, valid):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((normal_velocity, target_velocity, effective_mass, old_impulse, valid)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            target = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=slots[index])
            result.append(target)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)], (np.float32,) * 4 + (np.int32,))


def tgs_normal_impulse(normal_velocity, target_velocity, effective_mass, old_impulse, valid):
    """Simulate one update on (environment, contact) arrays."""
    nenv, nslot = valid.shape
    if not nenv or not nslot:
        return np.empty(valid.shape, np.float32), np.empty(valid.shape, np.float32)
    data = SimpleNamespace(nenv=nenv, normal_velocity=normal_velocity, target_velocity=target_velocity,
                           effective_mass=effective_mass, old_impulse=old_impulse, valid=valid)
    kernel = build(nslot=nslot)
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    return tuple(np.concatenate(parts).reshape(-1, nslot)[:nenv] for parts in zip(*batches, strict=True))
