"""Runtime world-basis exchange for an external renderer's instance and camera slots."""

from collections import namedtuple
from functools import lru_cache

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('render_basis_exchange',
                  ('world', 'normal', 'instance_id', 'visible', 'view', 'camera_id', 'camera_active',
                   'linear_velocity', 'angular_velocity', 'basis', 'length_scale'),
                  ('transform', 'normal', 'reverse_winding', 'instance_id', 'view', 'camera_id',
                   'linear_velocity', 'angular_velocity'))
_Frame = make_data_class(BINDING.reads)
RenderBasisExchange = namedtuple('RenderBasisExchange', BINDING.writes)


def _words(ids, active):
    ids = np.broadcast_to(ids, active.shape)
    if ids.dtype.kind not in 'iu' or (ids[active] < 0).any() or (ids[active] > np.iinfo(np.int64).max).any():
        raise ValueError('active IDs must be nonnegative integers fitting int64')
    return np.ascontiguousarray(ids, np.int64).view(np.int32).reshape(*active.shape, 2)


def bind(instances, view, camera_id, linear_velocity, angular_velocity, basis, length_scale, camera_active=True):
    """Pack render_basis_exchange inputs. Only the two slot counts specialize the frame program."""
    shape = instances.visible.shape
    nenv, count = shape
    if (instances.world.shape != (*shape, 4, 4) or instances.normal.shape != (*shape, 3, 3)
            or instances.instance_id.shape != shape or instances.visible.dtype != np.bool_
            or linear_velocity.shape != (*shape, 3) or angular_velocity.shape != (*shape, 3)
            or view.ndim != 4 or view.shape[0] != nenv or view.shape[2:] != (4, 4)):
        raise ValueError('inconsistent instance, velocity or camera shapes')
    if any(array.dtype != np.float32 for array in (instances.world, instances.normal, view,
                                                   linear_velocity, angular_velocity)):
        raise TypeError('frame inputs must be float32')
    axes = np.broadcast_to(np.asarray(basis, np.float32), (nenv, 3, 3))
    units = np.broadcast_to(np.asarray(length_scale, np.float32), (nenv,))
    if not np.isfinite(units).all() or (units <= 0).any():
        raise ValueError('length_scale must be finite and positive')
    cameras = np.broadcast_to(np.asarray(camera_active, bool), view.shape[:2])
    frame = _Frame(nenv, np.float32, instances.world, instances.normal,
                   _words(instances.instance_id, instances.visible), instances.visible, view,
                   _words(camera_id, cameras), cameras, linear_velocity, angular_velocity, axes, units)
    return (count, view.shape[1]), frame


def _masked(cx, source, mask, fill=0):
    result = cx.temp(*source.shape, dtype=cx.dtypes[source.slot])
    cx.issue('fill', result, result, fill)
    for col in range(source.shape[1]):
        cx.issue('copy_if', result.cols(col), source.cols(col), mask)
    return result


def _expand(cx, axes, rows):
    result = cx.temp(rows, 9)
    cx.issue('fill', result, result, 1.)
    cx.issue('mul_rows', result, result, axes)
    return result


def _determinant(cx, matrix):
    cross = _math.emit_cross(cx, matrix.cols(0, 3), matrix.cols(3, 3))
    det = _math.emit_dot3(cx, cross, matrix.cols(6, 3))
    cx.release(cross)
    return det


def _scale(cx, value, factor):
    for col in range(value.shape[1]):
        cx.issue('mul_rows', value.cols(col), value.cols(col), factor)
    return value


def emit(cx):
    """Borrow resident inputs and return all eight result tiles in binding order."""
    fields = cx.fields
    active, cameras = fields['visible'], fields['camera_active']
    count = active.shape[0]
    axes, units = fields['basis'], fields['length_scale']
    inverse = emit_recip(cx, units)
    determinant = _determinant(cx, axes)
    mirror = cx.binary('lt', determinant, 0.)
    cx.release(determinant)
    sign = cx.binary('scale', mirror, -2.)
    cx.release(mirror)
    cx.issue('offset', sign, sign, 1.)
    rotation = _expand(cx, axes, count)
    world = _masked(cx, fields['world'], active)
    matrix, position = cx.temp(count, 9), cx.temp(count, 3)
    for row in range(3):
        cx.issue('copy', matrix.cols(3 * row, 3), world.cols(4 * row, 3))
        cx.issue('copy', position.cols(row), world.cols(4 * row + 3))
    orientation = _determinant(cx, matrix)
    cx.issue('mul_rows', orientation, orientation, sign)
    reverse = cx.temp(count, 1, nl.int32)
    cx.issue('lt', reverse, orientation, 0.)
    cx.release(orientation)

    linear_part = _scale(cx, _math.emit_mat_mat(cx, rotation, matrix), units)
    translation = _scale(cx, _math.emit_mat_vec(cx, rotation, position), units)
    for row in range(3):
        cx.issue('copy', world.cols(4 * row, 3), linear_part.cols(3 * row, 3))
        cx.issue('copy', world.cols(4 * row + 3), translation.cols(row))
    for tile in (matrix, position, linear_part, translation):
        cx.release(tile)

    def rotate(name, product, factor):
        source = _masked(cx, fields[name], active)
        result = product(cx, rotation, source)
        cx.release(source)
        return _scale(cx, result, factor)

    normal = rotate('normal', _math.emit_mat_mat, inverse)
    linear = rotate('linear_velocity', _math.emit_mat_vec, units)
    angular = rotate('angular_velocity', _math.emit_mat_vec, sign)
    cx.release(rotation)
    cx.release(sign)
    view = _masked(cx, fields['view'], cameras)
    camera_axes = _expand(cx, axes, cameras.shape[0])
    for row in range(4):
        xyz = view.cols(4 * row, 3)
        external = _math.emit_mat_vec(cx, camera_axes, xyz)
        cx.issue('copy', xyz, _scale(cx, external, inverse))
        cx.release(external)
    cx.release(camera_axes)
    cx.release(inverse)
    return (world, normal, reverse, _masked(cx, fields['instance_id'], active, -1), view,
            _masked(cx, fields['camera_id'], cameras, -1), linear, angular)


class ExchangeKernel(_conv.Kernel):
    def run(self, frame, launch):
        batches = [launch(*batch) for batch in self.batches(frame)]
        if not batches:
            raise ValueError('expected a nonempty frame')
        arrays = [np.concatenate(parts).reshape(-1, *parts[0].shape[2:])[:frame.nenv]
                  for parts in zip(*batches, strict=True)]
        world, normal, reverse, ids, view, cameras, linear, angular = arrays
        return RenderBasisExchange(world.reshape(frame.world.shape), normal.reshape(frame.normal.shape),
                                   reverse[..., 0].astype(bool), ids.view(np.int64)[..., 0],
                                   view.reshape(frame.view.shape), cameras.view(np.int64)[..., 0], linear, angular)

    def simulate(self, frame):
        return self.run(frame, self.simulate_batch)


@lru_cache(maxsize=32)
def build(m, G=1):
    count, cameras = m
    if count < 1 or cameras < 1:
        raise ValueError('expected positive instance and camera slot counts')
    cx = _conv.Context(G)
    layout = ((count, 16), (count, 9), (count, 2), (count, 1), (cameras, 16), (cameras, 2), (cameras, 1),
              (count, 3), (count, 3), (1, 9), (1, 1))
    integers = ('visible', 'camera_active', 'instance_id', 'camera_id')
    for name, shape in zip(BINDING.reads, layout, strict=True):
        cx.fields[name] = cx.temp(*shape, dtype=nl.int32 if name in integers else nl.float32)
    targets = tuple(tile.slot for tile in emit(cx))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(world, normal, instance_id, visible, view, camera_id, camera_active,
               linear_velocity, angular_velocity, basis, length_scale):
        inputs = (world, normal, instance_id, visible, view, camera_id, camera_active,
                  linear_velocity, angular_velocity, basis, length_scale)
        slots = [nl.ndarray(shapes[num], dtypes[num], buffer=nl.sbuf) for num in range(len(shapes))]
        for num in range(len(inputs)):
            nisa.dma_copy(dst=slots[num], src=inputs[num])
        _conv.execute_ops(slots, ops)
        outputs = tuple(nl.ndarray(shapes[num], dtypes[num], buffer=nl.shared_hbm) for num in targets)
        for index, num in enumerate(targets):
            nisa.dma_copy(dst=outputs[index], src=slots[num])
        return outputs

    cx.instructions['DMA'] = len(layout) + len(targets)
    return ExchangeKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                          kernel, shapes[:len(layout)],
                          tuple(np.int32 if name in integers else np.float32 for name in BINDING.reads))


def render_basis_exchange(*args, **kwargs):
    spec, frame = bind(*args, **kwargs)
    return build(spec).simulate(frame)
