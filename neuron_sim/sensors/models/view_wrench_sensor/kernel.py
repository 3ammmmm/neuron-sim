"""Per-environment wrench bindings, mount transforms and six-channel calibration."""

from dataclasses import dataclass, replace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.types import Binding

BINDING = Binding('view_wrench_sensor',
                  ('force', 'torque', 'point', 'xpos', 'xquat', 'source_id', 'body_id',
                   'mount_pos', 'mount_quat', 'matrix', 'zero', 'bounds'),
                  ('raw', 'calibrated', 'saturated'))


@dataclass(frozen=True)
class WrenchData:
    force: np.ndarray
    torque: np.ndarray
    point: np.ndarray
    xpos: np.ndarray
    xquat: np.ndarray
    source_id: np.ndarray
    body_id: np.ndarray
    mount_pos: np.ndarray
    mount_quat: np.ndarray
    matrix: np.ndarray
    zero: np.ndarray
    bounds: np.ndarray
    raw: np.ndarray
    calibrated: np.ndarray
    saturated: np.ndarray

    @property
    def nenv(self):
        return len(self.force)

    @property
    def dtype(self):
        return self.force.dtype

    @property
    def dimensions(self):
        return self.force.shape[1], self.xpos.shape[1], self.source_id.shape[1]

    def replace(self, **updates):
        return replace(self, **updates)


def prepare(force, torque, point, xpos, xquat, source_id, body_id, mount_pos, mount_quat, matrix, zero, bounds):
    """Pack float32 reference inputs; each sensor parameter may also have a leading E axis."""
    nenv, sources, _ = force.shape
    bodies = xpos.shape[1]
    source_id = np.asarray(source_id)
    sensors = source_id.shape[-1]

    def sensor_array(value, *tail):
        value = np.asarray(value)
        shape = (nenv, sensors, *tail)
        if value.shape not in (shape, shape[1:]):
            raise ValueError(f'expected {shape} or {shape[1:]}')
        return np.broadcast_to(value, shape)

    def indices(value, count):
        ids = sensor_array(value)
        if ids.dtype.kind not in 'iu' or not ((ids >= 0) & (ids < count)).all():
            raise ValueError('invalid sensor binding')
        return ids.astype(np.int32, copy=False)

    for value, shape in ((force, (nenv, sources, 3)), (torque, force.shape), (point, force.shape),
                         (xpos, (nenv, bodies, 3)), (xquat, (nenv, bodies, 4))):
        if value.shape != shape:
            raise ValueError(f'expected {shape}')
    params = (sensor_array(mount_pos, 3), sensor_array(mount_quat, 4), sensor_array(matrix, 6, 6),
              sensor_array(zero, 6), sensor_array(bounds, 6, 2))
    if any(value.dtype != np.float32 for value in (force, torque, point, xpos, xquat, *params)):
        raise TypeError('expected float32 wrench inputs')
    limits = params[-1]
    if not np.isfinite(limits).all() or not (limits[..., 0] < limits[..., 1]).all():
        raise ValueError('expected finite increasing channel bounds')
    shape = (nenv, sensors, 6)
    return WrenchData(force, torque, point, xpos, xquat, indices(source_id, sources), indices(body_id, bodies),
                      *params, np.empty(shape, np.float32), np.empty(shape, np.float32), np.empty(shape, bool))


def _gather(cx, ids, *tables):
    sensors = ids.shape[0]
    outputs = tuple(cx.temp(sensors, table.shape[1]) for table in tables)
    mask = cx.temp(sensors, max(table.shape[1] for table in tables))
    for index in range(tables[0].shape[0]):
        if index:
            take = cx.binary('ge', ids, index)
            for col in range(mask.shape[1]):
                cx.issue('copy', mask.cols(col), take)
            cx.release(take)
        for table, output in zip(tables, outputs, strict=True):
            for sensor in range(sensors):
                dest, source = output.rows(sensor, 1), table.rows(index, 1)
                if index:
                    cx.issue('copy_if', dest, source, mask.rows(sensor, 1).cols(0, table.shape[1]))
                else:
                    cx.issue('copy', dest, source)
    cx.release(mask)
    return outputs


def _calibrate(cx, raw, matrix, zero, bounds):
    sensors = raw.shape[0]
    delta = cx.binary('sub', raw, zero)
    reading, low, high = (cx.temp(sensors, 6) for _ in range(3))
    for channel in range(6):
        products = cx.binary('mul', matrix.cols(6 * channel, 6), delta)
        cx.issue('sum_cols', reading.cols(channel), products)
        cx.release(products)
        cx.issue('copy', low.cols(channel), bounds.cols(2 * channel))
        cx.issue('copy', high.cols(channel), bounds.cols(2 * channel + 1))
    cx.release(delta)
    below = cx.binary('greater', low, reading)
    above = cx.binary('greater', reading, high)
    cx.issue('copy_if', reading, low, below)
    cx.issue('copy_if', reading, high, above)
    saturated = cx.temp(sensors, 6, nl.int32)
    cx.issue('add', saturated, below, above)
    for tile in (low, high, below, above):
        cx.release(tile)
    return reading, saturated


def emit(cx, model, constants):
    fields = cx.fields
    pos, quat = _gather(cx, fields['body_id'], fields['xpos'], fields['xquat'])
    origin = _math.emit_rotate(cx, fields['mount_pos'], quat)
    cx.issue('add', origin, pos, origin)
    cx.release(pos)
    world = _math.emit_quat_mul(cx, quat, fields['mount_quat'])
    inverse = _math.emit_quat_inv(cx, world)
    cx.release(world)
    cx.release(quat)
    force, torque, point = _gather(cx, fields['source_id'], fields['force'], fields['torque'], fields['point'])
    cx.issue('sub', point, point, origin)
    cx.release(origin)
    shift = _math.emit_cross(cx, point, force)
    cx.issue('add', torque, torque, shift)
    cx.release(shift)
    cx.release(point)
    raw = cx.temp(force.shape[0], 6)
    for offset, vector in ((0, force), (3, torque)):
        local = _math.emit_rotate(cx, vector, inverse)
        cx.issue('copy', raw.cols(offset, 3), local)
        cx.release(local)
        cx.release(vector)
    cx.release(inverse)
    fields['raw'] = raw
    fields['calibrated'], fields['saturated'] = _calibrate(cx, raw, fields['matrix'], fields['zero'], fields['bounds'])


def build(m, G=1):
    """Specialize only on (source count, body count, sensor count) and batch width."""
    if not isinstance(m, tuple):
        return m.cache((__name__, G), lambda: build((m.nsource, m.nbody, m.nsensor), G))
    sources, bodies, sensors = m
    if min(m) < 1:
        raise ValueError('expected nonempty source, body and sensor sets')
    cx = _conv.Context(G)
    shapes = ((sources, 3),) * 3 + ((bodies, 3), (bodies, 4)) + tuple(
        (sensors, width) for width in (1, 1, 3, 4, 36, 6, 12))
    types = (np.float32,) * 5 + (np.int32,) * 2 + (np.float32,) * 5
    for name, shape, dtype in zip(BINDING.reads, shapes, types, strict=True):
        cx.fields[name] = cx.temp(*shape, nl.int32 if dtype == np.int32 else nl.float32)
    emit(cx, m, ())
    targets = tuple(cx.fields[name].slot for name in BINDING.writes)
    slots, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(force, torque, point, xpos, xquat, source_id, body_id, mount_pos, mount_quat, matrix, zero, bounds):
        args = (force, torque, point, xpos, xquat, source_id, body_id, mount_pos, mount_quat, matrix, zero, bounds)
        tiles = [nl.ndarray(shape, dtypes[num], buffer=nl.sbuf) for num, shape in enumerate(slots)]
        for num, arg in enumerate(args):
            nisa.dma_copy(dst=tiles[num], src=arg)
        _conv.execute_ops(tiles, ops)
        outputs = tuple(nl.ndarray(slots[num], dtypes[num], buffer=nl.shared_hbm) for num in targets)
        for index, num in enumerate(targets):
            nisa.dma_copy(dst=outputs[index], src=tiles[num])
        return outputs

    cx.instructions['DMA'] = len(types) + len(targets)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, slots[:len(types)], types)
