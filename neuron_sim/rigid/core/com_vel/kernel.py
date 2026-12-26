"""Top-down body velocities, grouped by joint sequence within each level."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math.kernel import emit_motion_cross
from neuron_sim.rigid.core.com_vel.static import BINDING, velocity_groups
from neuron_sim.types import EnableBit, JointType


def _block(cx, velocity, dofs, translation=False):
    total = None
    for indices in dofs.T:
        axis = conv.gather_static(cx, cx.fields["cdof"], indices)
        if translation:
            derivative = cx.temp(*axis.shape)
            cx.issue("fill", derivative, derivative, 0.)
        else:
            derivative = emit_motion_cross(cx, velocity, axis)
        conv.scatter_static(cx, cx.fields["cdof_dot"], indices, derivative)
        cx.release(derivative)
        speed = conv.gather_static(cx, cx.fields["qvel"], indices)
        for component in range(6):
            column = axis.cols(component)
            cx.issue("mul", column, column, speed)
        cx.release(speed)
        if total is None:
            total = axis
        else:
            cx.issue("add", total, total, axis)
            cx.release(axis)
    cx.issue("add", velocity, velocity, total)
    cx.release(total)


def emit(cx, model, constants):
    """Append the sweep to resident field tiles; qvel uses (nv, 1) rows."""
    if model.opt.enableflags & EnableBit.SLEEP:
        raise NotImplementedError("com_vel enableflags SLEEP")
    output = cx.fields["cvel"]
    world = output.rows(0, 1)
    cx.issue("fill", world, world, 0.)
    groups = velocity_groups(model)
    for level in conv.for_levels_down(model):
        if level[0] == 0:
            continue
        for local, joints in groups[int(level[0])]:
            bodies = level[local]
            velocity = conv.gather_static(cx, output, model.body_parentid[bodies])
            for kind, dofs in joints:
                if kind == JointType.FREE:
                    _block(cx, velocity, dofs[:, :3], translation=True)
                    dofs = dofs[:, 3:]
                _block(cx, velocity, dofs)
            conv.scatter_static(cx, output, bodies, velocity)
            cx.release(velocity)


def _build(model, group):
    cx = conv.Context(group)
    if model.nv:
        cx.fields["qvel"] = cx.temp(model.nv, 1)
        cx.fields["cdof"] = cx.temp(model.nv, 6)
    inputs = tuple(cx.fields)
    cx.fields["cvel"] = cx.temp(model.nbody, 6)
    if model.nv:
        cx.fields["cdof_dot"] = cx.temp(model.nv, 6)
    outputs = tuple(name for name in BINDING.writes if name in cx.fields)
    destinations = tuple(cx.fields[name].slot for name in outputs)
    emit(cx, model, ())
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    input_shapes = (shapes[0][:3], shapes[1]) if inputs else ()
    cx.instructions["DMA"] += len(inputs) + len(outputs)

    @nki.jit
    def com_vel_kernel(qvel=None, cdof=None):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        if inputs:
            nisa.dma_copy(dst=slots[0], src=qvel.reshape(shapes[0]))
            nisa.dma_copy(dst=slots[1], src=cdof)
        conv.execute_ops(slots, ops)
        results = []
        for index in destinations:
            result = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.slot_bytes,
                       com_vel_kernel, input_shapes, input_names=inputs, output_names=outputs)


def build(m, G=1):
    if type(G) is not int or G < 1:
        raise ValueError("G must be a positive integer")
    return m.cache((__name__, G), lambda: _build(m, G))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
