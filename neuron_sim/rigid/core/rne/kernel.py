"""Batched recursive Newton–Euler forces in the COM frame."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.rigid.core.rne.static import BINDING
from neuron_sim.runtime.tree import body_levels
from neuron_sim.types import DisableBit, EnableBit


def emit_cacc(cx, model, flg_acc=False):
    """Return a caller-owned body acceleration tile, optionally including qacc."""
    if model.opt.enableflags & EnableBit.SLEEP:
        raise NotImplementedError("rne: enableflags SLEEP (awake-body filtering)")
    cacc = cx.temp(model.nbody, 6)
    cx.issue("fill", cacc, cacc, 0.)
    if not model.opt.disableflags & DisableBit.GRAVITY:
        for axis, gravity in enumerate(model.opt.gravity):
            component = cacc.rows(0, 1).cols(3 + axis)
            cx.issue("fill", component, component, -float(gravity))
    terms = [("cdof_dot", "qvel")]
    if flg_acc:
        terms.append(("cdof", "qacc"))
    if model.nv:
        for direction, scalar in terms:
            product = cx.temp(model.nv, 6)
            for axis in range(6):
                cx.issue("mul", product.cols(axis), cx.fields[direction].cols(axis), cx.fields[scalar])
            conv.scatter_add_static(cx, cacc, model.dof_bodyid, product)
            cx.release(product)
    for level in body_levels(model)[1:]:
        parents = conv.gather_static(cx, cacc, model.body_parentid[level])
        conv.scatter_add_static(cx, cacc, level, parents)
        cx.release(parents)
    return cacc


def emit_cfrc(cx, cacc):
    """Return caller-owned local body forces (before the subtree sum)."""
    inertia, velocity = cx.fields["cinert"], cx.fields["cvel"]
    force = _math.emit_inert_mul(cx, inertia, cacc)
    momentum = _math.emit_inert_mul(cx, inertia, velocity)
    correction = _math.emit_motion_cross_force(cx, velocity, momentum)
    cx.release(momentum)
    cx.issue("add", force, force, correction)
    cx.release(correction)
    world = force.rows(0, 1)
    cx.issue("fill", world, world, 0.)
    return force


def emit(cx, model, constants, flg_acc=False):
    """Write qfrc_bias in SBUF. Acceleration mode also reads cx.fields['qacc']."""
    if not model.nv:
        return
    cacc = emit_cacc(cx, model, flg_acc)
    force = emit_cfrc(cx, cacc)
    cx.release(cacc)
    for level in reversed(body_levels(model)[1:]):
        children = conv.gather_static(cx, force, level)
        conv.scatter_add_static(cx, force, model.body_parentid[level], children)
        cx.release(children)
    selected = conv.gather_static(cx, force, model.dof_bodyid)
    cx.release(force)
    cx.issue("mul", selected, selected, cx.fields["cdof"])
    cx.issue("sum_cols", cx.fields["qfrc_bias"], selected)
    cx.release(selected)


def _build(model, group, flg_acc=False):
    cx = conv.Context(group)
    dofs, bodies = model.nv, model.nbody
    if not dofs:
        @nki.jit
        def empty_kernel():
            return ()

        return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions,
                           cx.peak, empty_kernel, (), input_names=(), output_names=())

    inputs = BINDING.reads + (("qacc",) if flg_acc else ())
    sizes = ((dofs, 1), (bodies, 10), (dofs, 6), (dofs, 6), (bodies, 6)) + (((dofs, 1),) if flg_acc else ())
    for name, size in zip(inputs, sizes, strict=True):
        cx.fields[name] = cx.temp(*size)
    dst = cx.temp(dofs, 1)
    cx.fields["qfrc_bias"] = dst
    emit(cx, model, {}, flg_acc)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    input_shapes = tuple((128, group, rows) if width == 1 else (128, group, rows, width) for rows, width in sizes)
    output_shape = (128, group, dofs)
    out_slot = dst.slot
    cx.instructions["DMA"] += len(inputs) + 1

    @nki.jit
    def rne_kernel(qvel, cinert, cdof, cdof_dot, cvel, qacc=None):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        fields = (qvel, cinert, cdof, cdof_dot, cvel, qacc)
        for index in range(len(inputs)):
            nisa.dma_copy(dst=slots[index], src=fields[index].reshape(shapes[index]))
        conv.execute_ops(slots, ops)
        result = nl.ndarray(output_shape, dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=result, src=slots[out_slot].reshape(output_shape))
        return result

    if cx.slot_bytes > conv.CAPACITY:
        raise conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {conv.CAPACITY}')
    return conv.Kernel(BINDING.segment, inputs, BINDING.writes, group, cx.instructions, cx.slot_bytes,
                       rne_kernel, input_shapes)


def build(m, G=1):
    if type(G) is not int or G < 1:
        raise ValueError("G must be a positive integer")
    return m.cache((__name__, G), lambda: _build(m, G))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
