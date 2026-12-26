"""Inline world-point Jdot qvel using the point Jacobian rates (MuJoCo mj_jacDot) and their contraction with qvel."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.rigid.core import jac_dot as _jac_dot
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="point_jdot_velocity",
    summary="Linear and angular Jdot times qvel at world points fixed to bodies.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)

BINDING = Binding('point_jdot_velocity', ('cdof', 'cdof_dot', 'cvel', 'subtree_com', 'qvel', 'points'),
                  ('linear', 'angular'))


def emit(cx, model, points, bodies):
    """Return caller-owned linear and angular [128,G,k,3] tiles.

    Supply the resident fields and world points of _jac_dot.emit, plus
    cx.fields['qvel'] shaped [128,G,nv,1] from the same frame.
    """
    if points.shape != (len(bodies), 3):
        raise ValueError('one world point per static body id required')
    qvel = cx.fields['qvel']
    jacp_dot, jacr_dot = _jac_dot.emit(cx, model, points, bodies)
    linear, angular = cx.temp(len(bodies), 3), cx.temp(len(bodies), 3)
    for derivative, output in ((jacp_dot, linear), (jacr_dot, angular)):
        for index in range(len(bodies)):
            terms = derivative.rows(index * model.nv, model.nv)
            for axis in range(3):
                column = terms.cols(axis)
                cx.issue('mul', column, column, qvel)
            total = output.rows(index, 1)
            cx.issue('copy', total, terms.rows(0, 1))
            for dof in range(1, model.nv):
                cx.issue('add', total, total, terms.rows(dof, 1))
        cx.release(derivative)
    return linear, angular


def build(model, G=1, *, bodies):
    """Build a standalone batch probe for a static sequence of body ids."""
    bodies = tuple(map(int, bodies))

    def make():
        cx = _conv.Context(G)
        sizes = ((model.nv, 6), (model.nv, 6), (model.nbody, 6), (model.nbody, 3), (model.nv, 1), (len(bodies), 3))
        for name, size in zip(BINDING.reads, sizes, strict=True):
            cx.fields[name] = cx.temp(*size)
        outputs = emit(cx, model, cx.fields['points'], bodies)
        dests = tuple(tile.slot for tile in outputs)
        shapes, ops = tuple(cx.shapes), tuple(cx.ops)
        cx.instructions['DMA'] += len(sizes) + len(outputs)

        @nki.jit
        def kernel(cdof, cdof_dot, cvel, subtree_com, qvel, points):
            slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
            for index, argument in enumerate((cdof, cdof_dot, cvel, subtree_com, qvel, points)):
                nisa.dma_copy(dst=slots[index], src=argument)
            _conv.execute_ops(slots, ops)
            result = []
            for dest in dests:
                target = nl.ndarray(shapes[dest], dtype=nl.float32, buffer=nl.shared_hbm)
                nisa.dma_copy(dst=target, src=slots[dest])
                result.append(target)
            return tuple(result)

        return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                            kernel, shapes[:len(sizes)])

    return model.cache((__name__, G, bodies), make)
