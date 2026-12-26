# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: resident trial mass delta.
"""Mass cost relative to the start, for one supplied step per environment."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives import matvec as _matvec
from neuron_sim.solver.core.solver_common import kernel as _solver
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="ls_mass_delta",
    summary="Mass part of the line-search cost change for one supplied step per environment.",
    reference=(),
    kernel=("build", "BINDING", "emit_mass_delta"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_ls_mass_delta', ('M', 'offset', 'search', 'alpha'), ('mass_delta',))


def emit_mass_delta(cx, offset, search, mass_search, alpha):
    """Borrow three column tiles and a scalar; return an owned scalar. Lower with _solver.execute_ops."""
    if offset.shape != search.shape or mass_search.shape != search.shape or search.shape[1] != 1:
        raise ValueError('expected matching offset, search and mass_search columns')
    if alpha.shape != (1, 1):
        raise ValueError('expected one trial step per environment')
    if not search.shape[0]:
        return _solver._sum(cx, search)
    products = cx.binary('mul', offset, mass_search)
    linear = _solver._sum(cx, products)
    cx.issue('mul', products, search, mass_search)
    quadratic = _solver._sum(cx, products)
    cx.release(products)
    cx.issue('scale', quadratic, quadratic, 0.5)
    cx.issue('mul', quadratic, quadratic, alpha)
    cx.issue('add', linear, linear, quadratic)
    cx.release(quadratic)
    cx.issue('mul', linear, linear, alpha)
    return linear


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))


def _build(model, group):
    cx = _conv.Context(group)
    inputs = tuple(cx.temp(rows, 1) for rows in (model.nC, model.nv, model.nv, 1))
    mass, offset, search, alpha = inputs
    mass_search = _matvec.emit_mp(cx, model, mass, search)
    delta = emit_mass_delta(cx, offset, search, mass_search, alpha)
    cx.release(mass_search)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    output = delta.slot
    sources = tuple(tile.slot for tile in inputs if tile.shape[0])
    cx.instructions['DMA'] += len(sources) + 1

    def lower(arguments):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) if shape[2] else None for shape in shapes]
        for index, source in enumerate(sources):
            nisa.dma_copy(dst=slots[source], src=arguments[index])
        _solver.execute_ops(slots, ops)
        result = nl.ndarray(shapes[output], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=result, src=slots[output])
        return result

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
