# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: resident mass derivatives.
"""Directional derivatives of the mass cost at a supplied trial step."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives import matvec as _matvec
from neuron_sim.solver.core.solver_common import kernel as _solver
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="linesearch_mass_derivatives",
    summary="Slope and curvature of the mass cost at a supplied line-search step.",
    reference=(),
    kernel=("build", "BINDING", "emit_mass_derivatives"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)

BINDING = Binding('_linesearch_mass_derivatives', ('M', 'offset', 'search', 'alpha'), ('slope', 'curvature'))


def emit_mass_derivatives(cx, model, mass, offset, search, alpha):
    """Borrow resident inputs; return caller-owned slope and curvature scalar tiles."""
    if mass.shape != (model.nC, 1) or offset.shape != (model.nv, 1) or search.shape != offset.shape:
        raise ValueError('expected lower-CSR M and matching offset and search columns')
    if alpha.shape != (1, 1):
        raise ValueError('expected one trial step per environment')
    if not model.nv:
        return _solver._sum(cx, search), _solver._sum(cx, search)
    mass_search = _matvec.emit_mp(cx, model, mass, search)
    product = cx.binary('mul', offset, mass_search)
    slope = _solver._sum(cx, product)
    cx.issue('mul', product, search, mass_search)
    cx.release(mass_search)
    curvature = _solver._sum(cx, product)
    cx.release(product)
    change = cx.binary('mul', alpha, curvature)
    cx.issue('add', slope, slope, change)
    cx.release(change)
    return slope, curvature


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))


def _build(model, group):
    cx = _conv.Context(group)
    inputs = tuple(cx.temp(size, 1) for size in (model.nC, model.nv, model.nv, 1))
    outputs = tuple(tile.slot for tile in emit_mass_derivatives(cx, model, *inputs))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    sources = tuple(tile.slot for tile in inputs if tile.shape[0])
    cx.instructions['DMA'] += len(sources) + len(outputs)

    def lower(arguments):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) if shape[2] else None for shape in shapes]
        for index, source in enumerate(sources):
            nisa.dma_copy(dst=slots[source], src=arguments[index])
        _solver.execute_ops(slots, ops)
        results = []
        for slot in outputs:
            result = nl.ndarray(shapes[slot], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[slot])
            results.append(result)
        return tuple(results)

    if model.nv:
        @nki.jit
        def kernel(matrix, offset, search, alpha):
            return lower((matrix, offset, search, alpha))
    else:
        @nki.jit
        def kernel(alpha):
            return lower((alpha,))

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions,
                        cx.peak, kernel, tuple(shapes[index] for index in sources),
                        input_names=tuple(BINDING.reads[index] for index in sources))
