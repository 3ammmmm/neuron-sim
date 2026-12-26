"""Body-mounted drag samples with static ownership and runtime affine flow."""

from collections import namedtuple
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import Context, Kernel, execute_ops, gather_static, scatter_add_static
from neuron_sim.primitives.vector_math.kernel import _release, emit_cross, emit_dot3, emit_mat_mat, emit_mat_t_vec, emit_mat_vec
from neuron_sim.types import Binding

BINDING = Binding('body_drag_view',
                  ('xpos', 'xmat', 'xipos', 'com_velocity', 'angular_velocity', 'local_pos', 'material_mat',
                   'linear', 'quadratic', 'flow_velocity', 'flow_gradient'),
                  ('relative_velocity', 'point_force', 'body_force', 'body_torque', 'body_power'))
BodyDragView = namedtuple('BodyDragView', BINDING.writes)


def emit(cx, body_id, xpos, xmat, xipos, com_velocity, angular_velocity, local_pos, material_mat,
         linear, quadratic, flow_velocity, flow_gradient):
    """Borrow resident inputs and return five owned tiles in binding order."""
    rotation = gather_static(cx, xmat, body_id)
    offset = emit_mat_vec(cx, rotation, local_pos)
    position = gather_static(cx, xpos, body_id)
    arm = gather_static(cx, xipos, body_id)
    cx.issue('sub', arm, position, arm)
    cx.issue('add', arm, arm, offset)
    cx.issue('add', position, position, offset)
    cx.release(offset)

    omega = gather_static(cx, angular_velocity, body_id)
    spin = emit_cross(cx, omega, arm)
    cx.release(omega)
    relative = gather_static(cx, com_velocity, body_id)
    cx.issue('add', relative, relative, spin)
    cx.release(spin)
    flow_rows = (0,) * len(body_id)
    gradient = gather_static(cx, flow_gradient, flow_rows)
    variation = emit_mat_vec(cx, gradient, position)
    _release(cx, gradient, position)
    flow = gather_static(cx, flow_velocity, flow_rows)
    cx.issue('add', flow, flow, variation)
    cx.issue('sub', relative, relative, flow)
    _release(cx, flow, variation)

    axes = emit_mat_mat(cx, rotation, material_mat)
    cx.release(rotation)
    speed = emit_mat_t_vec(cx, axes, relative)
    drag = cx.binary('mul', linear, speed)
    resistance = cx.binary('abs', speed)
    cx.issue('mul', resistance, quadratic, resistance)
    cx.issue('mul', resistance, resistance, speed)
    cx.issue('add', drag, drag, resistance)
    cx.release(resistance)
    cx.issue('neg', drag, drag)
    force = emit_mat_vec(cx, axes, drag)
    cx.issue('offset', force, force, 0.)
    power = emit_dot3(cx, drag, speed)
    _release(cx, axes, drag, speed)
    torque = emit_cross(cx, arm, force)
    cx.release(arm)

    totals = []
    for term in (force, torque, power):
        total = cx.temp(xpos.shape[0], term.shape[1])
        cx.issue('fill', total, total, 0.)
        scatter_add_static(cx, total, body_id, term)
        totals.append(total)
    _release(cx, torque, power)
    return BodyDragView(relative, force, *totals)


class DragKernel(Kernel):
    def run(self, xpos, xmat, xipos, com_velocity, angular_velocity, local_pos, material_mat,
            linear, quadratic, flow_velocity, flow_gradient):
        nenv, nbody, count = len(xpos), self.shapes[0][2], self.shapes[5][2]
        body = (nenv, nbody, 3)
        point = (nenv, count, 3)
        data = SimpleNamespace(nenv=nenv)
        for name, value, shape in (('xpos', xpos, body), ('xmat', xmat, body + (3,)), ('xipos', xipos, body),
                                   ('com_velocity', com_velocity, body), ('angular_velocity', angular_velocity, body),
                                   ('flow_velocity', flow_velocity, (nenv, 3)),
                                   ('flow_gradient', flow_gradient, (nenv, 3, 3))):
            if value.shape != shape or value.dtype != np.float32:
                raise ValueError(f'expected float32 {name} of shape {shape}')
            setattr(data, name, value)
        for name, value in zip(self.reads[5:9], (local_pos, material_mat, linear, quadratic), strict=True):
            shape = point + (3,) if name == 'material_mat' else point
            setattr(data, name, np.broadcast_to(np.asarray(value, np.float32), shape))
        if not ((data.linear >= 0).all() and (data.quadratic >= 0).all()):
            raise ValueError('drag coefficients must be nonnegative')
        result = BodyDragView(*(np.zeros(shape, np.float32) for shape in (point, point, body, body, body[:2])))
        if count:
            width = 128 * self.G
            for index, args in enumerate(self.batches(data)):
                for dest, src in zip(result, self.simulate_batch(*args), strict=True):
                    chunk = dest[index * width:(index + 1) * width]
                    chunk[:] = src.reshape(width, *dest.shape[1:])[:len(chunk)]
        return result


def build(body_id, nbody, G=1):
    """Specialize to the body table size and ordered sample ownership only."""
    ids = np.asarray(body_id)
    if ids.ndim != 1 or ids.dtype.kind not in 'iu' or (ids < 0).any() or (ids >= nbody).any():
        raise ValueError('expected a vector of valid body indices')
    cx = Context(G)
    inputs = [cx.temp(nbody, width) for width in (3, 9, 3, 3, 3)]
    inputs.extend(cx.temp(len(ids), width) for width in (3, 9, 3, 3))
    inputs.extend((cx.temp(1, 3), cx.temp(1, 9)))
    outputs = tuple(tile.slot for tile in emit(cx, ids.tolist(), *inputs)) if ids.size else ()
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs) if outputs else 0

    @nki.jit
    def kernel(xpos, xmat, xipos, com_velocity, angular_velocity, local_pos, material_mat,
               linear, quadratic, flow_velocity, flow_gradient):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, value in enumerate((xpos, xmat, xipos, com_velocity, angular_velocity, local_pos, material_mat,
                                       linear, quadratic, flow_velocity, flow_gradient)):
            nisa.dma_copy(dst=slots[index], src=value)
        execute_ops(slots, ops)
        results = []
        for slot in outputs:
            result = nl.ndarray(shapes[slot], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[slot])
            results.append(result)
        return tuple(results)

    return DragKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                      kernel, shapes[:len(inputs)])


def body_drag_view(xpos, xmat, xipos, com_velocity, angular_velocity, body_id, local_pos,
                   material_mat, linear, quadratic, flow_velocity, flow_gradient, *, G=1):
    return build(body_id, xpos.shape[1], G).run(xpos, xmat, xipos, com_velocity, angular_velocity, local_pos,
                                               material_mat, linear, quadratic, flow_velocity, flow_gradient)
