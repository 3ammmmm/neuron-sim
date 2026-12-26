"""Compose actual-path tendon and applied user wrenches about each root COM."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.postconstraint import post_tendon_path_force as _post_tendon_path_force, post_user_wrench as _post_user_wrench
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="tendon_user_body_wrench",
    summary="External body wrench from tendon path forces and user-applied loads about each root centre of mass.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)

BINDING = Binding('_tendon_user_body_wrench', ('subtree_com', 'xfrc_applied', 'xipos',
                  *_post_tendon_path_force.BINDING.reads[:-1]), ('cfrc_ext',))


def emit(cx, model, subtree_com, xfrc_applied, xipos, ten_wrapadr, ten_wrapnum, wrap_obj, wrap_xpos, ten_frc):
    """Borrow source tiles and return an owned body-major torque:force table."""
    tendon = _post_tendon_path_force.emit(cx, model, ten_wrapadr, ten_wrapnum, wrap_obj, wrap_xpos, ten_frc,
                                          subtree_com)
    user = _post_user_wrench.emit(cx, model, xfrc_applied, xipos, subtree_com)
    cx.issue('add', tendon, tendon, user)
    cx.release(user)
    return tendon


def build(model, G=1):
    cx = _conv.Context(G)
    bodies, tendons, points = model.nbody, len(model.tendon_type), 2 * len(model.wrap_type)
    sizes = [(bodies, 3), (bodies, 6), (bodies, 3)]
    if tendons:
        sizes.extend(((tendons, 1), (tendons, 1), (points, 1), (points, 3), (tendons, 1)))
    ports = len(sizes)
    reads = BINDING.reads[:ports]
    integer = {'ten_wrapadr', 'ten_wrapnum', 'wrap_obj'}
    fields = [cx.temp(*size, nl.int32 if name in integer else nl.float32)
              for name, size in zip(reads, sizes, strict=True)]
    dst = emit(cx, model, *(fields + [None] * (len(BINDING.reads) - ports))).slot
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += ports + 1

    @nki.jit
    def kernel(subtree_com, xfrc_applied, xipos, ten_wrapadr=None, ten_wrapnum=None, wrap_obj=None,
               wrap_xpos=None, ten_frc=None):
        sources = (subtree_com, xfrc_applied, xipos, ten_wrapadr, ten_wrapnum, wrap_obj, wrap_xpos, ten_frc)
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(ports):
            nisa.dma_copy(dst=slots[index], src=sources[index])
        _conv.execute_ops(slots, ops)
        output = nl.ndarray(shapes[dst], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=slots[dst])
        return output

    return _conv.Kernel(BINDING.segment, reads, BINDING.writes, G, cx.instructions, cx.peak, kernel, shapes[:ports],
                        tuple(np.int32 if name in integer else np.float32 for name in reads))
