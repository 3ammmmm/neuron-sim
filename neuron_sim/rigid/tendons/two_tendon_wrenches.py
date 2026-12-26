"""NKI composition of the multi_tendon_wrench reference using resident path snapshots."""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.postconstraint import post_tendon_path_force as _post_tendon_path_force
from neuron_sim.rigid.tendons.tendon_path_slice import kernel as _tendon_path_slice
from neuron_sim.rigid.tendons.tendon_path_slice.kernel import execute_ops
from neuron_sim.types import Binding, TendonType

OPERATOR = Operator(
    name="two_tendon_wrenches",
    summary="Sum the body wrenches of two spatial tendons from resident path snapshots.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)

BINDING = Binding('_two_tendon_wrenches', _post_tendon_path_force.BINDING.reads, ('cfrc_ext',))


def emit(cx, model, ten_wrapadr, ten_wrapnum, wrap_obj, wrap_xpos, ten_frc, subtree_com):
    """Borrow whole path tables; return an owned [body, torque:force] contribution."""
    if tuple(model.tendon_type) != (TendonType.SPATIAL, TendonType.SPATIAL):
        raise ValueError('expected two spatial tendons')
    origin = cx.temp(1, 1, nl.int32)
    cx.issue('fill', origin, origin, 0)
    total = None
    for tendon in range(2):
        valid, objects, points = _tendon_path_slice.emit(cx, ten_wrapadr, ten_wrapnum, wrap_obj, wrap_xpos, tendon)
        cx.release(valid)
        column = slice(tendon, tendon + 1)
        single = SimpleNamespace(nbody=model.nbody, body_rootid=model.body_rootid, site_bodyid=model.site_bodyid,
                                 geom_bodyid=model.geom_bodyid, wrap_type=model.wrap_type, wrap_objid=model.wrap_objid,
                                 wrap_prm=model.wrap_prm, tendon_adr=model.tendon_adr[column],
                                 tendon_num=model.tendon_num[column], tendon_type=model.tendon_type[column])
        capacity = 2 * int(model.tendon_num[tendon])
        contribution = _post_tendon_path_force.emit(
            cx, single, origin, ten_wrapnum.rows(tendon, 1), objects.rows(0, capacity), points.rows(0, capacity),
            ten_frc.rows(tendon, 1), subtree_com)
        cx.release(points)
        cx.release(objects)
        if total is None:
            total = contribution
        else:
            cx.issue('add', total, total, contribution)
            cx.release(contribution)
    cx.release(origin)
    return total


def build(model, G=1):
    cx = _conv.Context(G)
    capacity = 2 * len(model.wrap_type)
    fields = (cx.temp(2, 1, nl.int32), cx.temp(2, 1, nl.int32), cx.temp(capacity, 1, nl.int32),
              cx.temp(capacity, 3), cx.temp(2, 1), cx.temp(model.nbody, 3))
    target = emit(cx, model, *fields).slot
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(fields) + 1

    @nki.jit
    def kernel(ten_wrapadr, ten_wrapnum, wrap_obj, wrap_xpos, ten_frc, subtree_com):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, field in enumerate((ten_wrapadr, ten_wrapnum, wrap_obj, wrap_xpos, ten_frc, subtree_com)):
            nisa.dma_copy(dst=slots[index], src=field)
        execute_ops(slots, ops)
        out = nl.ndarray(shapes[target], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=out, src=slots[target])
        return out

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak, kernel,
                        shapes[:len(fields)], (np.int32,) * 3 + (np.float32,) * 3)
