"""Tree-sparse LᵀDL elimination on resident environment-partitioned tiles."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.rigid.core.factor_m.static import BINDING, diagonal_addresses, factor_levels
from neuron_sim.rigid.core.solve_m.static import factor_lanes
from neuron_sim.types import EnableBit


def _exact_seed(cx, value):
    return cx.binary("recip_exact", value)


def emit_factor(cx, model, matrix, qld, diag_inv, *, seed=None):
    """Keep the default reciprocal rounding for fused callers such as CG."""
    cx.issue("copy", qld, matrix)
    diagonal = diagonal_addresses(model)
    for level, (lanes, owner, _) in zip(factor_levels(model), factor_lanes(model), strict=True):
        diag, lower, _, source, multiplier, _, target = level
        current = conv.gather_static(cx, qld, diag)
        valid = cx.binary("ge", current, 1e-15)
        pivot = cx.select(valid, current, 1e-15)
        cx.release(valid)
        cx.release(current)
        conv.scatter_static(cx, qld, diag, pivot)
        inverse = emit_recip(cx, pivot, seed=seed)
        cx.release(pivot)
        conv.scatter_static(cx, diag_inv, np.searchsorted(diagonal, diag), inverse)
        if len(lower):
            factors = conv.gather_static(cx, qld, lower)
            scales = conv.gather_static(cx, inverse, owner)
            cx.issue("mul", factors, factors, scales)
            cx.release(scales)
            for lane in lanes:
                weights = conv.gather_static(cx, factors, np.searchsorted(lower, multiplier[lane]))
                values = conv.gather_static(cx, qld, source[lane])
                cx.issue("mul", values, values, weights)
                cx.release(weights)
                prior = conv.gather_static(cx, qld, target[lane])
                cx.issue("sub", prior, prior, values)
                cx.release(values)
                conv.scatter_static(cx, qld, target[lane], prior)
                cx.release(prior)
            conv.scatter_static(cx, qld, lower, factors)
            cx.release(factors)
        cx.release(inverse)


def emit(cx, model, constants=()):
    emit_factor(cx, model, cx.fields["M"], cx.fields["qLD"], cx.fields["qLDiagInv"], seed=_exact_seed)


def _build(model, group):
    if model.opt.enableflags & EnableBit.SLEEP:
        raise NotImplementedError("factor_m: enableflags SLEEP (awake-DoF filtering)")
    cx = conv.Context(group)
    for name, rows in zip((*BINDING.reads, *BINDING.writes), (model.nC, model.nC, model.nv), strict=True):
        cx.fields[name] = cx.temp(rows, 1)
    emit(cx, model)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    input_shape = shapes[0][:3]
    cx.instructions["DMA"] += 3

    @nki.jit
    def factor_kernel(matrix):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=slots[0], src=matrix.reshape(shapes[0]))
        conv.execute_ops(slots, ops)
        factors = nl.ndarray(shapes[1][:3], dtype=nl.float32, buffer=nl.shared_hbm)
        inverse = nl.ndarray(shapes[2][:3], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=factors, src=slots[1].reshape(shapes[1][:3]))
        nisa.dma_copy(dst=inverse, src=slots[2].reshape(shapes[2][:3]))
        return factors, inverse

    bound = cx.slot_bytes
    if bound > conv.CAPACITY:
        raise conv.CapacityError(f"{bound} bytes/partition exceeds {conv.CAPACITY}")
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions,
                       bound, factor_kernel, (input_shape,))


def build(m, G=1):
    if type(G) is not int or G < 1:
        raise ValueError("G must be a positive integer")
    return m.cache((__name__, G), lambda: _build(m, G))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
