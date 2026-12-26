"""Two-sided drag on a static boundary topology with runtime node geometry."""

from collections import namedtuple
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import Context, Kernel, execute_ops, gather_static, scatter_add_static
from neuron_sim.primitives.vector_math.kernel import _release, _scale, emit_cross, emit_dot3, emit_scale_add
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding('fem_surface_drag', ('position', 'velocity', 'flow', 'density', 'normal_coeff', 'tangent_coeff'),
                  ('area', 'normal', 'material_velocity', 'face_force', 'external_force', 'total_force',
                   'total_moment', 'fluid_force', 'fluid_moment', 'dissipation_power'))
FemSurfaceDrag = namedtuple('FemSurfaceDrag', BINDING.writes)
_WEIGHTS = (3, 3, 3, 8, 8, 8, 27)


def _length(cx, vector, *, unit=False):
    square = emit_dot3(cx, vector, vector)
    zero = cx.binary('fill', square, 0.)
    positive = cx.binary('greater', square, zero)
    safe = cx.select(positive, square, 1.)
    inverse = emit_rsqrt(cx, safe)
    _release(cx, safe, zero)
    length = cx.binary('mul', square, inverse)
    cx.release(square)
    if unit:
        factor = cx.select(positive, inverse, 0.)
        direction = _scale(cx, factor, vector)
        cx.release(factor)
    _release(cx, positive, inverse)
    return (length, direction) if unit else length


def _interpolate(cx, field, faces, output, *, packed):
    count = len(faces)

    def point(index):
        return output.rows(index * count, count) if packed else output.cols(index * 3, 3)

    for index, nodes in enumerate(faces.T):
        values = gather_static(cx, field, nodes)
        cx.issue('copy', point(index), values)
        cx.release(values)
    for index in range(3):
        midpoint = point(index + 3)
        cx.issue('add', midpoint, point((index + 1) % 3), point((index + 2) % 3))
        cx.issue('scale', midpoint, midpoint, .5)
    cx.issue('add', point(6), point(0), point(1))
    cx.issue('add', point(6), point(6), point(2))
    cx.issue('scale', point(6), point(6), 1 / 3)


def _repeat(cx, field):
    rows, width = field.shape
    result = cx.temp(rows * 7, width)
    for index in range(7):
        cx.issue('copy', result.rows(index * rows, rows), field)
    return result


def _integrand(cx, relative, normal, normal_coeff, tangent_coeff):
    direction = _repeat(cx, normal)
    speed = emit_dot3(cx, relative, direction)
    tangent = _scale(cx, speed, direction)
    cx.issue('sub', tangent, relative, tangent)
    slip = _length(cx, tangent)
    pressure = _repeat(cx, normal_coeff)
    magnitude = cx.binary('abs', speed)
    cx.issue('mul', pressure, pressure, magnitude)
    cx.issue('mul', pressure, pressure, speed)
    cx.release(magnitude)
    shear = _repeat(cx, tangent_coeff)
    cx.issue('mul', shear, shear, slip)
    normal_force = _scale(cx, pressure, direction)
    force = emit_scale_add(cx, normal_force, shear, tangent)
    _release(cx, normal_force, direction, tangent)
    power = cx.binary('mul', pressure, speed)
    cx.issue('mul', slip, slip, slip)
    cx.issue('mul', shear, shear, slip)
    cx.issue('add', power, power, shear)
    _release(cx, speed, pressure, shear, slip)
    return force, power


def _sum_rows(cx, field):
    result = cx.temp(1, field.shape[1])
    cx.issue('copy', result, field.rows(0, 1))
    for index in range(1, field.shape[0]):
        cx.issue('add', result, result, field.rows(index, 1))
    return result


def emit(cx, faces, position, velocity, flow, density, normal_coeff, tangent_coeff):
    """Borrow node/face tiles and return resident outputs in binding order."""
    count = len(faces)
    first, second, third = (gather_static(cx, position, nodes) for nodes in faces.T)
    cx.issue('sub', second, second, first)
    cx.issue('sub', third, third, first)
    cross = emit_cross(cx, second, third)
    _release(cx, first, second, third)
    area, normal = _length(cx, cross, unit=True)
    cx.release(cross)
    cx.issue('scale', area, area, .5)

    material = cx.temp(count, 21)
    _interpolate(cx, velocity, faces, material, packed=False)
    difference = cx.binary('sub', flow, velocity)
    relative = cx.temp(count * 7, 3)
    _interpolate(cx, difference, faces, relative, packed=True)
    cx.release(difference)
    force, power = _integrand(cx, relative, normal, normal_coeff, tangent_coeff)
    cx.release(relative)

    factor = cx.binary('mul', area, density)
    face_force = cx.temp(count, 3)
    face_power = cx.temp(count, 1)
    for index, weight in enumerate(_WEIGHTS):
        scale = cx.binary('scale', factor, weight / 120)
        sample = force.rows(index * count, count)
        for axis in range(3):
            cx.issue('mul', sample.cols(axis), sample.cols(axis), scale)
        loss = power.rows(index * count, count)
        cx.issue('mul', loss, loss, scale)
        cx.release(scale)
        for total, term in ((face_force, sample), (face_power, loss)):
            if index == 0:
                cx.issue('copy', total, term)
            else:
                cx.issue('add', total, total, term)
    _release(cx, factor, power)
    dissipation = _sum_rows(cx, face_power)
    cx.release(face_power)

    external = cx.temp(*position.shape)
    cx.issue('fill', external, external, 0.)
    center = cx.binary('scale', force.rows(6 * count, count), 1 / 3)
    edges = force.rows(3 * count, 3 * count)
    cx.issue('scale', edges, edges, .5)
    for index, nodes in enumerate(faces.T):
        load = force.rows(index * count, count)
        for opposite in range(3):
            if opposite != index:
                cx.issue('add', load, load, edges.rows(opposite * count, count))
        cx.issue('add', load, load, center)
        scatter_add_static(cx, external, nodes, load)
    _release(cx, center, force)
    total = _sum_rows(cx, external)
    moments = emit_cross(cx, position, external)
    moment = _sum_rows(cx, moments)
    cx.release(moments)
    return FemSurfaceDrag(area, normal, material, face_force, external, total, moment,
                          cx.binary('neg', total), cx.binary('neg', moment), dissipation)


class DragKernel(Kernel):
    def run(self, position, velocity, flow, density, normal_coeff, tangent_coeff):
        nodes, count = self.shapes[0][2], self.shapes[3][2]
        if position.shape != (len(position), nodes, 3) or velocity.shape != position.shape:
            raise ValueError('expected matching node states (env, node, 3)')
        if position.dtype != np.float32 or velocity.dtype != np.float32:
            raise TypeError('expected float32 node states')
        data = SimpleNamespace(nenv=len(position), position=position, velocity=velocity,
                               flow=np.broadcast_to(np.asarray(flow, np.float32), position.shape))
        for name, value in zip(self.reads[3:], (density, normal_coeff, tangent_coeff), strict=True):
            field = np.broadcast_to(np.asarray(value, np.float32), (data.nenv, count))
            if not np.isfinite(field).all() or (field < 0).any():
                raise ValueError('expected finite nonnegative coefficients')
            setattr(data, name, field)
        tails = ((count,), (count, 3), (count, 7, 3), (count, 3), (nodes, 3), (3,), (3,), (3,), (3,), ())
        result = FemSurfaceDrag(*(np.zeros((data.nenv, *tail), np.float32) for tail in tails))
        if count:
            width = 128 * self.G
            for index, args in enumerate(self.batches(data)):
                for dst, src in zip(result, self.simulate_batch(*args), strict=True):
                    chunk = dst[index * width:(index + 1) * width]
                    chunk[:] = src.reshape(width, *dst.shape[1:])[:len(chunk)]
        return result


def build(faces, nnode, G=1):
    """Specialize only to node count and oriented boundary connectivity."""
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer faces (face, 3)')
    if (faces < 0).any() or (faces >= nnode).any():
        raise IndexError('face node out of bounds')
    cx = Context(G)
    inputs = [cx.temp(nnode, 3) for _ in range(3)] + [cx.temp(len(faces), 1) for _ in range(3)]
    outputs = tuple(tile.slot for tile in emit(cx, faces, *inputs)) if len(faces) else ()
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(position, velocity, flow, density, normal_coeff, tangent_coeff):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, value in enumerate((position, velocity, flow, density, normal_coeff, tangent_coeff)):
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


def fem_surface_drag(position, velocity, faces, flow, density, normal_coeff, tangent_coeff, *, G=1):
    return build(faces, position.shape[1], G).run(position, velocity, flow, density, normal_coeff, tangent_coeff)
