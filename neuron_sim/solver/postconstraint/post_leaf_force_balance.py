"""Internal body wrenches with user-applied loads as the only external source."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.postconstraint import post_body_net_force as _post_body_net_force, post_user_wrench as _post_user_wrench
from neuron_sim.solver.postconstraint.postconstraint_force_scan import kernel as _postconstraint_force_scan
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="post_leaf_force_balance",
    summary="Internal body wrenches with user-applied loads as the only external source.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)

BINDING = Binding('_post_leaf_force_balance', ('cinert', 'cvel', 'cacc', 'xipos', 'subtree_com', 'xfrc_applied'),
                  ('cfrc_int',))


def emit(cx, model, cinert, cvel, cacc, xipos, subtree_com, xfrc_applied):
    """Borrow resident motion and load fields; return the owned internal wrench tile."""
    external = _post_user_wrench.emit(cx, model, xfrc_applied, xipos, subtree_com)
    net = _post_body_net_force.emit(cx, cinert, cvel, cacc, external)
    cx.release(external)
    internal = _postconstraint_force_scan.emit(cx, model, net)
    cx.release(net)
    return internal


def build(model, G=1):
    cx = _conv.Context(G)
    inputs = [cx.temp(model.nbody, width) for width in (10, 6, 6, 3, 3, 6)]
    dst = emit(cx, model, *inputs).slot
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + 1

    @nki.jit
    def kernel(cinert, cvel, cacc, xipos, subtree_com, xfrc_applied):
        tiles = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, field in enumerate((cinert, cvel, cacc, xipos, subtree_com, xfrc_applied)):
            nisa.dma_copy(dst=tiles[index], src=field)
        _conv.execute_ops(tiles, ops)
        output = nl.ndarray(shapes[dst], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=tiles[dst])
        return output

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)])
