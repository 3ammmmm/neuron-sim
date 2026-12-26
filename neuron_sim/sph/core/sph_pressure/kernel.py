"""Standalone NKI implementation of the linear SPH equation of state."""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.types import Binding

BINDING = Binding("sph_pressure", ("density", "reference_density", "pressure_coefficient", "valid"), ("pressure",))


def emit(cx, model, constants):
    fields = cx.fields
    pressure = fields["pressure"]
    valid = fields["valid"]
    cx.issue("fill", pressure, pressure, 0.)
    cx.issue("copy_if", pressure, fields["density"], valid)
    for op, name in (("sub", "reference_density"), ("mul", "pressure_coefficient")):
        material = cx.select(valid, fields[name], 0.)
        cx.issue(op, pressure, pressure, material)
        cx.release(material)


def build(m, G=1):
    """Specialize the standalone linear kernel for m particles per environment."""
    if type(m) is not int or m < 1:
        raise ValueError("expected a positive particle count")
    cx = conv.Context(G)
    for name in (*BINDING.reads, *BINDING.writes):
        cx.fields[name] = cx.temp(m, 1, nl.int32 if name == "valid" else nl.float32)
    emit(cx, m, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    output = cx.fields["pressure"].slot
    inputs = len(BINDING.reads)
    cx.instructions["DMA"] += inputs + 1

    @nki.jit
    def kernel(density, reference_density, pressure_coefficient, valid):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, source in enumerate((density, reference_density, pressure_coefficient, valid)):
            nisa.dma_copy(dst=slots[index], src=source)
        conv.execute_ops(slots, ops)
        pressure = nl.ndarray(shapes[output], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=pressure, src=slots[output])
        return pressure

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       kernel, shapes[:inputs], (np.float32, np.float32, np.float32, np.int32))


def sph_pressure(density, reference_density, pressure_coefficient, valid, *, eos):
    """Broadcast material and mask views, then simulate one launch per 128 environments."""
    if eos != "linear":
        raise ValueError(f"Unsupported SPH equation of state: {eos!r}")
    if density.ndim != 2 or density.dtype != np.float32:
        raise TypeError("expected float32 density with shape (nenv, nparticle)")
    mask = np.broadcast_to(valid, density.shape)
    if mask.dtype != np.bool_:
        raise TypeError("expected boolean validity")
    nenv, particles = density.shape
    data = SimpleNamespace(nenv=nenv, density=density, valid=mask,
                           reference_density=np.broadcast_to(reference_density, density.shape),
                           pressure_coefficient=np.broadcast_to(pressure_coefficient, density.shape))
    if not density.size:
        return np.empty_like(density)
    kernel = build(particles)
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    return np.concatenate(batches).reshape(-1, particles)[:nenv]
