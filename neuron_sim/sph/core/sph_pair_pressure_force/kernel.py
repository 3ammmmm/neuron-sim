"""One runtime SPH pair per environment, with a shared pressure scale."""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding

BINDING = Binding("sph_pair_pressure_force", ("mass", "density", "pressure", "grad_i", "valid", "pair_valid"),
                  ("force",))


def _active_pair(cx, squared):
    """Exclude densities at or above 2**64 before float32 squaring, then reject rounded zeros."""
    fields = cx.fields
    density = fields["density"]
    zero = cx.binary("fill", density, 0.)
    positive = cx.binary("greater", density, zero)
    bounded = cx.binary("lt", density, 2.**64)
    cx.issue("mul", positive, positive, bounded)
    cx.release(bounded)
    usable = cx.select(fields["valid"], positive, 0.)
    cx.release(positive)
    cx.issue("fill", squared, squared, 0.)
    cx.issue("copy_if", squared, density, usable)
    cx.issue("mul", squared, squared)
    cx.issue("greater", usable, squared, zero)
    cx.release(zero)
    both = cx.binary("mul", usable.rows(0, 1), usable.rows(1, 1))
    cx.release(usable)
    active = cx.select(fields["pair_valid"], both, 0.)
    cx.release(both)

    gradient = fields["grad_i"]
    nonnegative = cx.binary("ge", gradient, 0.)
    nonpositive = cx.binary("le", gradient, 0.)
    cx.issue("mul", nonnegative, nonnegative, nonpositive)
    cx.release(nonpositive)
    all_zero = cx.temp(1, 1)
    cx.issue("min_cols", all_zero, nonnegative)
    cx.release(nonnegative)
    cx.issue("lt", all_zero, all_zero, 1.)
    cx.issue("mul", active, active, all_zero)
    cx.release(all_zero)
    return active


def _reciprocal(cx, value):
    return cx.binary("recip_exact", value)


def emit(cx, model, constants):
    fields = cx.fields
    squared = cx.temp(2, 1)
    active = _active_pair(cx, squared)
    mask = cx.temp(2, 1)
    for end in range(2):
        cx.issue("copy", mask.rows(end, 1), active)
    denominator = cx.select(mask, squared, 1.)
    cx.release(squared)
    pressure = cx.select(mask, fields["pressure"], 0.)
    # The correctly rounded reciprocal: on the chip the table seed plus one float32 Newton step lands one ulp
    # below 1/d for every power of two (measured on trn2; 2 - (1 - 2**-24) rounds back to 1, so further steps
    # do not move it), while the vector engine's reciprocal is the correctly rounded float32 1/d (0 ulp on all
    # of 2,048 values, powers of two and uniform on [0.01, 100]). In the simulator both give the same reciprocal.
    terms = emit_div(cx, pressure, denominator, seed=_reciprocal, steps=0)
    cx.release(pressure)
    cx.release(denominator)
    total = cx.binary("add", terms.rows(0, 1), terms.rows(1, 1))
    cx.release(terms)
    mass = cx.select(mask, fields["mass"], 0.)
    cx.release(mask)
    scale = cx.binary("mul", mass.rows(0, 1), mass.rows(1, 1))
    cx.release(mass)
    cx.issue("neg", scale, scale)
    cx.issue("mul", scale, scale, total)
    cx.release(total)

    force = fields["force"]
    first = force.rows(0, 1)
    cx.issue("fill", first, first, 0.)
    for axis in range(3):
        component = first.cols(axis)
        cx.issue("copy_if", component, fields["grad_i"].cols(axis), active)
        cx.issue("mul", component, component, scale)
    cx.issue("neg", force.rows(1, 1), first)
    cx.release(scale)
    cx.release(active)


def build(m=None, G=1):
    if m is not None:
        return m.cache((__name__, G), lambda: build(G=G))
    cx = conv.Context(G)
    for name in ("mass", "density", "pressure"):
        cx.fields[name] = cx.temp(2, 1)
    cx.fields["grad_i"] = cx.temp(1, 3)
    cx.fields["valid"] = cx.temp(2, 1, nl.int32)
    cx.fields["pair_valid"] = cx.temp(1, 1, nl.int32)
    cx.fields["force"] = cx.temp(2, 3)
    emit(cx, m, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    output = cx.fields["force"].slot
    inputs = len(BINDING.reads)
    cx.instructions["DMA"] = inputs + 1
    if cx.slot_bytes > conv.CAPACITY:
        raise conv.CapacityError(f"{cx.slot_bytes} bytes/partition exceeds {conv.CAPACITY}")

    @nki.jit
    def kernel(mass, density, pressure, grad_i, valid, pair_valid):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, source in enumerate((mass, density, pressure, grad_i, valid, pair_valid)):
            nisa.dma_copy(dst=slots[index], src=source)
        conv.execute_ops(slots, ops)
        force = nl.ndarray(shapes[output], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=force, src=slots[output])
        return force

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       kernel, shapes[:inputs], (np.float32,) * 4 + (np.int32,) * 2)


def sph_pair_pressure_force(mass, density, pressure, grad_i, valid, pair_valid, *, G=1):
    """Pack reference inputs and launch one physical batch at a time."""
    density = np.asarray(density)
    if density.ndim != 2 or density.shape[1] != 2 or density.dtype != np.float32:
        raise ValueError("expected float32 density of shape (nenv, 2)")
    nenv = len(density)
    data = SimpleNamespace(nenv=nenv, mass=np.asarray(mass), density=density, pressure=np.asarray(pressure),
                           grad_i=np.asarray(grad_i), valid=np.asarray(valid, bool),
                           pair_valid=np.asarray(pair_valid, bool))
    if not data.mass.shape == data.pressure.shape == data.valid.shape == density.shape:
        raise ValueError("mass, pressure and valid must match density")
    if data.grad_i.shape != (nenv, 3) or data.pair_valid.shape != (nenv,):
        raise ValueError("expected one gradient and pair flag per environment")
    leaf = build(G=G)
    force = np.empty((nenv, 2, 3), np.float32)
    width = 128 * G
    for batch, inputs in enumerate(leaf.batches(data)):
        chunk = force[batch * width:(batch + 1) * width]
        chunk[:] = leaf.simulate_batch(*inputs).reshape(width, 2, 3)[:len(chunk)]
    return force
