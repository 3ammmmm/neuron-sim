"""Unconstrained generalized force and acceleration on resident SBUF tiles."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math.kernel import _point_directions, emit_dot3
from neuron_sim.rigid.core.solve_m.kernel import emit_solve
from neuron_sim.rigid.core.acceleration.static import BINDING
from neuron_sim.types import EnableBit, IntegratorType


def emit(cx, model, constants=()):
    if model.opt.enableflags & EnableBit.SLEEP:
        raise NotImplementedError("acceleration: enableflags SLEEP (awake-DoF filtering)")
    if model.opt.integrator == IntegratorType.DISCRETE:
        raise NotImplementedError("acceleration: DISCRETE integrator (implicit effective metric)")
    fields = cx.fields
    smooth = fields["qfrc_smooth"]
    cx.issue("sub", smooth, fields["qfrc_passive"], fields["qfrc_bias"])
    cx.issue("add", smooth, smooth, fields["qfrc_applied"])
    cx.issue("add", smooth, smooth, fields["qfrc_actuator"])
    wrench = fields["xfrc_applied"]
    force = cx.binary("fill", smooth, 0.)
    torque = cx.binary("fill", smooth, 0.)
    directions = _point_directions(cx, model, fields["cdof"], fields["subtree_com"], fields["xipos"],
                                   range(model.nbody))
    for body, dof, linear, angular in directions:
        for total, direction, start in ((force, linear, 0), (torque, angular, 3)):
            term = emit_dot3(cx, direction, wrench.rows(body, 1).cols(start, 3))
            target = total.rows(dof, 1)
            cx.issue("add", target, target, term)
            cx.release(term)
    cx.issue("add", force, force, torque)
    cx.release(torque)
    cx.issue("add", smooth, smooth, force)
    cx.release(force)
    cx.model = model
    emit_solve(cx, fields["qLD"], fields["qLDiagInv"], smooth, fields["qacc_smooth"])


def _build(model, group):
    cx = conv.Context(group)
    tails = {"xfrc_applied": (model.nbody, 6), "xipos": (model.nbody, 3),
             "subtree_com": (model.nbody, 3), "cdof": (model.nv, 6), "qLD": (model.nC,)}
    input_shapes = tuple((128, group, *tails.get(name, (model.nv,))) for name in BINDING.reads)
    for name in (*BINDING.reads, *BINDING.writes):
        rows, *width = tails.get(name, (model.nv,))
        cx.fields[name] = cx.temp(rows, width[0] if width else 1)
    emit(cx, model)
    bound = cx.slot_bytes
    if bound > conv.CAPACITY:
        raise conv.CapacityError(f"{bound} bytes/partition exceeds {conv.CAPACITY}")
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions["DMA"] += len(BINDING.reads) + len(BINDING.writes)

    @nki.jit
    def acceleration_kernel(passive, bias, applied, actuator, wrench, position, com, cdof, factors, inverse):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        inputs = (passive, bias, applied, actuator, wrench, position, com, cdof, factors, inverse)
        for index, field in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=field.reshape(shapes[index]))
        conv.execute_ops(slots, ops)
        force = nl.ndarray(shapes[10][:3], dtype=nl.float32, buffer=nl.shared_hbm)
        acceleration = nl.ndarray(shapes[11][:3], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=force, src=slots[10].reshape(shapes[10][:3]))
        nisa.dma_copy(dst=acceleration, src=slots[11].reshape(shapes[11][:3]))
        return force, acceleration

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions,
                       bound, acceleration_kernel, input_shapes)


def build(m, G=1):
    if type(G) is not int or G < 1:
        raise ValueError("G must be a positive integer")
    return m.cache((__name__, G), lambda: _build(m, G))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
