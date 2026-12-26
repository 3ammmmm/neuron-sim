"""Advance MPM positions using this frame's recovered particle velocities."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import Context, Kernel, execute_ops
from neuron_sim.types import Binding

BINDING = Binding("mpm_particle_advection", ("position", "velocity_new", "dt", "particle_valid"), ("position_next",))


def emit(cx):
    position, velocity, step, valid = (cx.fields[name] for name in BINDING.reads)
    result = cx.fields["position_next"]
    cx.issue("copy", result, position)
    for axis in range(3):
        update = cx.select(valid, velocity.cols(axis), 0.)
        cx.issue("mul_rows", update, update, step)
        cx.issue("add", update, position.cols(axis), update)
        cx.issue("copy_if", result.cols(axis), update, valid)
        cx.release(update)


def build(m=None, G=1, *, nparticle):
    """Build for fixed particle capacity; supply dt once per environment."""
    if type(nparticle) is not int or nparticle < 1:
        raise ValueError("nparticle must be a positive integer")
    if m is not None:
        return m.cache((__name__, G, nparticle), lambda: build(G=G, nparticle=nparticle))
    cx = Context(G)
    cx.fields["position"] = cx.temp(nparticle, 3)
    cx.fields["velocity_new"] = cx.temp(nparticle, 3)
    cx.fields["dt"] = cx.temp(1, 1)
    cx.fields["particle_valid"] = cx.temp(nparticle, 1, nl.int32)
    result = cx.fields["position_next"] = cx.temp(nparticle, 3)
    emit(cx)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    index = result.slot
    cx.instructions["DMA"] += len(BINDING.reads) + 1

    @nki.jit
    def kernel(position, velocity_new, dt, particle_valid):
        slots = [nl.ndarray(shape, dtype=types[slot], buffer=nl.sbuf) for slot, shape in enumerate(shapes)]
        for slot, source in enumerate((position, velocity_new, dt, particle_valid)):
            nisa.dma_copy(dst=slots[slot], src=source)
        execute_ops(slots, ops)
        output = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=slots[index])
        return output

    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                  kernel, shapes[:index], (np.float32, np.float32, np.float32, np.int32))
