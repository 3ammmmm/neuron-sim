"""Post-constraint internal wrenches from resident body fields."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.postconstraint import post_body_net_force as _post_body_net_force
from neuron_sim.solver.postconstraint.postconstraint_force_scan import kernel as _postconstraint_force_scan
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="postconstraint_internal_tree",
    summary="Internal wrench of each body from resident inertia, velocity, acceleration and external wrench.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_postconstraint_internal_tree', ('cinert', 'cvel', 'cacc', 'cfrc_ext'), ('cfrc_int',))


def emit(cx, model, cinert, cvel, cacc, cfrc_ext):
    """Borrow the four inputs and return a caller-owned (nbody, 6) internal force tile."""
    net = _post_body_net_force.emit(cx, cinert, cvel, cacc, cfrc_ext)
    internal = _postconstraint_force_scan.emit(cx, model, net)
    cx.release(net)
    return internal


def build(model, G=1):
    """Wrap the resident composition for standalone measurement, without registering a stage."""
    cx = _conv.Context(G)
    inputs = [cx.temp(model.nbody, width) for width in (10, 6, 6, 6)]
    dst = emit(cx, model, *inputs).slot
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + 1

    @nki.jit
    def kernel(cinert, cvel, cacc, cfrc_ext):
        tiles = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, field in enumerate((cinert, cvel, cacc, cfrc_ext)):
            nisa.dma_copy(dst=tiles[index], src=field)
        _conv.execute_ops(tiles, ops)
        output = nl.ndarray(shapes[dst], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=tiles[dst])
        return output

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)])
