"""NKI implementation of the standalone restitution target contract in the unit's reference module."""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

BINDING = Binding("restitution_target", ("normal_velocity", "restitution", "valid", "enabled"),
                  ("restitution_target",))


def emit(cx, normal_velocity, restitution, valid, enabled):
    """Borrow four resident slot tiles and return an owned float32 target."""
    closing = cx.binary("lt", normal_velocity, 0.)
    allowed = cx.select(valid, closing, 0.)
    cx.release(closing)
    active = cx.select(enabled, allowed, 0.)
    cx.release(allowed)
    reversed_velocity = cx.binary("neg", normal_velocity)
    speed = cx.select(active, reversed_velocity, 0.)
    cx.release(reversed_velocity)
    ratio = cx.select(active, restitution, 0.)
    cx.release(active)
    cx.issue("mul", speed, speed, ratio)
    cx.release(ratio)
    return speed


def build(m=None, G=1, *, nslot=1):
    """Specialize only the batch geometry; all contact parameters are inputs."""
    if type(nslot) is not int or nslot < 1:
        raise ValueError("a physical batch needs a positive slot count")
    if m is not None:
        return m.cache((__name__, G, nslot), lambda: build(G=G, nslot=nslot))
    cx = _conv.Context(G)
    inputs = [cx.temp(nslot, 1, dtype) for dtype in (nl.float32, nl.float32, nl.int32, nl.int32)]
    target = emit(cx, *inputs).slot
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    shape = (128, G, nslot)
    cx.instructions["DMA"] = len(inputs) + 1

    @nki.jit
    def kernel(normal_velocity, restitution, valid, enabled):
        tiles = [nl.ndarray(size, dtype=dtype, buffer=nl.sbuf) for size, dtype in zip(shapes, dtypes, strict=True)]
        for index, field in enumerate((normal_velocity, restitution, valid, enabled)):
            nisa.dma_copy(dst=tiles[index].reshape(shape), src=field)
        _conv.execute_ops(tiles, ops)
        output = nl.ndarray(shape, dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=tiles[target].reshape(shape))
        return output

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, (shape,) * len(inputs), (np.float32, np.float32, np.int32, np.int32))


def restitution_target(normal_velocity, restitution, valid, enabled=True, *, G=1):
    """Simulate supplied (environment, slot) arrays without extending public Data."""
    if normal_velocity.dtype != np.float32:
        raise TypeError("kernel simulation requires float32 normal velocity")
    nenv, nslot = normal_velocity.shape
    data = SimpleNamespace(nenv=nenv, normal_velocity=normal_velocity,
                           restitution=np.broadcast_to(restitution, normal_velocity.shape),
                           valid=np.broadcast_to(valid, normal_velocity.shape),
                           enabled=np.broadcast_to(enabled, normal_velocity.shape))
    result = np.empty_like(normal_velocity)
    if not result.size:
        return result
    kernel = build(G=G, nslot=nslot)
    batch = 128 * G
    for index, args in enumerate(kernel.batches(data)):
        start = index * batch
        count = min(batch, nenv - start)
        args[2].reshape(batch, nslot)[count:] = 0
        output = kernel.simulate_batch(*args)
        result[start:start + count] = output.reshape(batch, nslot)[:count]
    return result
