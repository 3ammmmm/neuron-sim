"""Postconstraint body wrenches with user loads as the only external forces."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.postconstraint import post_user_wrench as _post_user_wrench, postconstraint_internal_tree as _postconstraint_internal_tree
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="post_force_forest",
    summary="External and internal body wrenches of a forest of trees with user loads as the only external forces.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)

BINDING = Binding('_post_force_forest', ('xfrc_applied', 'xipos', 'subtree_com', 'cinert', 'cvel', 'cacc'),
                  ('cfrc_ext', 'cfrc_int'))


def emit(cx, model, xfrc_applied, xipos, subtree_com, cinert, cvel, cacc):
    """Borrow resident inputs; both returned torque:force tiles belong to the caller."""
    external = _post_user_wrench.emit(cx, model, xfrc_applied, xipos, subtree_com)
    internal = _postconstraint_internal_tree.emit(cx, model, cinert, cvel, cacc, external)
    return external, internal


def build(model, G=1):
    cx = _conv.Context(G)
    inputs = [cx.temp(model.nbody, width) for width in (6, 3, 3, 10, 6, 6)]
    ext, inter = (tile.slot for tile in emit(cx, model, *inputs))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + 2

    @nki.jit
    def kernel(xfrc_applied, xipos, subtree_com, cinert, cvel, cacc):
        tiles = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, field in enumerate((xfrc_applied, xipos, subtree_com, cinert, cvel, cacc)):
            nisa.dma_copy(dst=tiles[index], src=field)
        _conv.execute_ops(tiles, ops)
        external = nl.ndarray(shapes[ext], nl.float32, buffer=nl.shared_hbm)
        internal = nl.ndarray(shapes[inter], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=external, src=tiles[ext])
        nisa.dma_copy(dst=internal, src=tiles[inter])
        return external, internal

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)])
