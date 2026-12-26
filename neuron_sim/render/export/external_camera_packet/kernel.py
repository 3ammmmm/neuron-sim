"""Runtime column-vector camera transforms on [128,G,cameras,components] tiles."""

from dataclasses import dataclass, field
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.ray_prim import kernel as _ray_prim
from neuron_sim.primitives import prim_recip
from neuron_sim.types import Binding, make_data_class


class CameraPacket(NamedTuple):
    view: np.ndarray
    projection: np.ndarray
    view_projection: np.ndarray
    inverse_view: np.ndarray
    inverse_projection: np.ndarray
    inverse_view_projection: np.ndarray
    ndc_to_pixel: np.ndarray
    pixel_to_ndc: np.ndarray
    valid: np.ndarray


BINDING = Binding('external_camera_packet', ('cam_xpos', 'cam_xmat', 'intrinsics', 'viewport', 'near', 'far',
                                              'orthographic', 'reverse_z'), CameraPacket._fields)
_Data = make_data_class(BINDING.reads + BINDING.writes)


@dataclass(frozen=True)
class CameraSpec:
    cameras: int
    _kernels: dict = field(default_factory=dict, init=False, repr=False, compare=False)

    def cache(self, key, factory):
        if key not in self._kernels:
            self._kernels[key] = factory()
        return self._kernels[key]


def bind(cam_xpos, cam_xmat, intrinsics, viewport, near, far, *, orthographic=False, reverse_z=False):
    shape = cam_xpos.shape[:2]
    if len(shape) != 2 or cam_xpos.shape != (*shape, 3) or cam_xmat.shape != (*shape, 3, 3):
        raise ValueError('expected cam_xpos (E,C,3) and cam_xmat (E,C,3,3)')
    if cam_xpos.dtype != np.float32 or cam_xmat.dtype != np.float32:
        raise TypeError('camera poses must be float32')
    if any(np.asarray(mode).dtype != bool for mode in (orthographic, reverse_z)):
        raise TypeError('orthographic and reverse_z must be boolean')
    if any(np.shape(value)[-1:] != (4,) for value in (intrinsics, viewport)):
        raise ValueError('intrinsics and viewport must end in four components')
    optics = [np.broadcast_to(np.asarray(value, np.float32), (*shape, 4)) for value in (intrinsics, viewport)]
    clips = [np.broadcast_to(np.asarray(value, np.float32), shape) for value in (near, far)]
    modes = [np.broadcast_to(mode, shape) for mode in (orthographic, reverse_z)]
    matrices = [np.empty((*shape, 4, 4), np.float32) for name in CameraPacket._fields[:-1]]
    data = _Data(shape[0], np.float32, cam_xpos, cam_xmat, *optics, *clips, *modes, *matrices, np.empty(shape, bool))
    return CameraSpec(shape[1]), data


def _execute(slots, ops):
    for instruction in ops:
        kind, dest, source, arg = instruction
        if kind == 'finite':
            nisa.activation(dst=_conv._view(slots, dest), data=_conv._view(slots, source), op=nl.is_finite)
        elif kind == 'expand':
            nisa.tensor_copy(dst=_conv._view(slots, dest), src=_conv._view(slots, source).broadcast(3, arg),
                             engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def emit(cx, model):
    """Assemble sparse rows, checking each complete transform before committing the packet."""
    work = _ray_prim._Work(cx)
    op, select, keep = work.op, work.select, work.keep
    pos, axes, lens, rect, near, far, ortho, reverse = (cx.fields[name] for name in BINDING.reads)
    zero, one = op('fill', near, 0.), op('fill', near, 1.)
    valid = op('copy', one)

    def require(condition):
        cx.issue('mul', valid, valid, condition)

    def check_finite(tile):
        flags = cx.temp(*tile.shape)
        cx.ops.append(('finite', flags.ref(), tile.ref(), None))
        cx.instructions['Scalar'] += 1
        reduced = cx.temp(model.cameras, 1)
        cx.issue('min_cols', reduced, flags)
        require(reduced)
        cx.release(reduced)
        cx.release(flags)

    def mul(first, second):
        return op('mul', first, second)

    def neg(value):
        return op('neg', value)

    def reciprocal(value):
        return keep(prim_recip.emit_recip(cx, select(valid, value, 1.), seed=_ray_prim._exact_seed, steps=0))

    for field_tile in (pos, axes, lens, rect, near, far):
        check_finite(field_tile)
    fx, fy, center_x, center_y = (lens.cols(index) for index in range(4))
    left, top, width, height = (rect.cols(index) for index in range(4))
    for value in (fx, fy, width, height, near):
        require(op('greater', value, zero))
    require(op('greater', far, near))
    rotation = keep(_math.emit_mat_t(cx, axes))
    rows = [rotation.cols(3 * row, 3) for row in range(3)]
    for row in range(3):
        for col in range(row + 1):
            dot = keep(_math.emit_dot3(cx, rows[row], rows[col]))
            error = op('offset', dot, -1.) if row == col else dot
            require(op('le', op('abs', error), 2.**-19))
    normal = keep(_math.emit_cross(cx, rows[0], rows[1]))
    require(op('greater', keep(_math.emit_dot3(cx, normal, rows[2])), zero))
    translation = neg(keep(_math.emit_mat_vec(cx, rotation, pos)))

    def rigid(matrix, offset):
        return [tuple(matrix.cols(3 * row + col) for col in range(3)) + (offset.cols(row),)
                for row in range(3)] + [(None, None, None, one)]

    view = rigid(rotation, translation)
    inverse_view = rigid(axes, pos)
    perspective = select(ortho, zero, -1.)
    parallel = select(ortho, one, 0.)
    projection, inverse, window, unwindow = [], [], [], []
    for axis, (focus, center, origin, size) in enumerate(((fx, center_x, left, width), (fy, center_y, top, height))):
        sign = 1. if axis == 0 else -1.
        pixel = reciprocal(size)
        scale = mul(op('scale', focus, 2.), pixel)
        shift = op('offset', mul(op('scale', center, 2. * sign), pixel), -sign)
        inv_scale = reciprocal(scale)
        half = op('scale', size, .5)
        diagonal = (None,) * axis
        trailing = (None,) * (1 - axis)
        projection.append((*diagonal, scale, *trailing, mul(shift, perspective), mul(shift, parallel)))
        inverse.append((*diagonal, inv_scale, *trailing, None, mul(neg(shift), inv_scale)))
        window.append((*diagonal, half if not axis else neg(half), *trailing, None, op('add', origin, half)))
        bias = op('offset', mul(op('scale', origin, -2. * sign), pixel), -sign)
        unwindow.append((*diagonal, op('scale', pixel, 2. * sign), *trailing, None, bias))

    span = op('sub', far, near)
    inv_span = reciprocal(span)
    far_ratio = mul(far, inv_span)
    slope = select(reverse, mul(near, inv_span), neg(far_ratio))
    intercept = mul(far_ratio, select(reverse, near, neg(near)))
    inv_intercept = reciprocal(select(ortho, one, intercept))
    depth_scale = select(ortho, select(reverse, inv_span, neg(inv_span)), slope)
    depth_bias = select(ortho, select(reverse, far_ratio, mul(neg(near), inv_span)), intercept)
    projection.extend([(None, None, depth_scale, depth_bias), (None, None, perspective, parallel)])
    inverse.extend([(None, None, select(ortho, select(reverse, span, neg(span)), 0.),
                     select(ortho, select(reverse, neg(far), neg(near)), -1.)),
                    (None, None, select(ortho, zero, inv_intercept), select(ortho, one, mul(slope, inv_intercept)))])
    window.extend([(None, None, one, None), (None, None, None, one)])
    unwindow.extend(window[2:])

    def compose(first, second):
        def product(row, column):
            terms = [rhs if lhs is one else lhs if rhs is one else mul(lhs, rhs)
                     for lhs, rhs in zip(row, column, strict=True) if lhs is not None and rhs is not None]
            if not terms:
                return None
            total = terms[0]
            for term in terms[1:]:
                total = op('add', total, term)
            return total

        return [[product(row, column) for column in zip(*second, strict=True)] for row in first]

    matrices = (view, projection, compose(projection, view), inverse_view, inverse, compose(inverse_view, inverse),
                window, unwindow)
    outputs = [cx.fields[name] for name in BINDING.writes[:-1]]
    for output, matrix in zip(outputs, matrices, strict=True):
        cx.issue('fill', output, output, 0.)
        for row, values in enumerate(matrix):
            for col, value in enumerate(values):
                if value is not None:
                    cx.issue('copy', output.cols(4 * row + col), value)
        check_finite(output)
    cx.issue('copy', cx.fields['valid'], valid)
    mask = keep(cx.temp(model.cameras, 16))
    cx.ops.append(('expand', mask.ref(), valid.ref(), 16))
    cx.instructions['Vector'] += 1
    for output in outputs:
        clean = cx.select(mask, output, 0.)
        cx.issue('copy', output, clean)
        cx.release(clean)
    work.finish()


def build(m: CameraSpec, G=1):
    cx = _conv.Context(G)
    widths = (3, 9, 4, 4, 1, 1, 1, 1) + (16,) * 8 + (1,)
    for name, width in zip(BINDING.reads + BINDING.writes, widths, strict=True):
        dtype = nl.int32 if name in ('orthographic', 'reverse_z', 'valid') else nl.float32
        cx.fields[name] = cx.temp(m.cameras, width, dtype)
    emit(cx, m)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(widths)

    @nki.jit
    def kernel(cam_xpos, cam_xmat, intrinsics, viewport, near, far, orthographic, reverse_z):
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        inputs = (cam_xpos, cam_xmat, intrinsics, viewport, near, far, orthographic, reverse_z)
        for index in range(8):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        _execute(slots, ops)
        outputs = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm) for index in range(8, 17)]
        for index in range(9):
            nisa.dma_copy(dst=outputs[index], src=slots[index + 8])
        return (outputs[0], outputs[1], outputs[2], outputs[3], outputs[4], outputs[5], outputs[6], outputs[7],
                outputs[8])

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:8], (np.float32,) * 6 + (np.int32,) * 2)


def external_camera_packet(cam_xpos, cam_xmat, intrinsics, viewport, near, far, *, orthographic=False, reverse_z=False):
    spec, data = bind(cam_xpos, cam_xmat, intrinsics, viewport, near, far,
                      orthographic=orthographic, reverse_z=reverse_z)
    result, _ = _conv.run_segment(spec, data, BINDING.segment)
    return CameraPacket(*(getattr(result, name) for name in BINDING.writes))
