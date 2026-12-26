"""Fused support @ nominal @ sensor errors and committed world mounts."""

from dataclasses import dataclass, replace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.types import Binding

BINDING = Binding('sensor_mount_randomization',
                  ('nominal', 'current', 'support', 'samples', 'low', 'high', 'group_ids', 'selected', 'restore'),
                  ('current', 'world'))


@dataclass(frozen=True)
class MountData:
    """Batched xyz+wxyz poses; group rows precede sensor rows in the six-channel inputs."""

    nominal: np.ndarray
    current: np.ndarray
    support: np.ndarray
    samples: np.ndarray
    low: np.ndarray
    high: np.ndarray
    group_ids: np.ndarray
    selected: np.ndarray
    restore: np.ndarray
    world: np.ndarray

    @property
    def dtype(self):
        return self.nominal.dtype

    @property
    def nenv(self):
        return len(self.nominal)

    def replace(self, **updates):
        return replace(self, **updates)


def prepare(site_pos, site_quat, group_ids, xpos, xquat, *, group_samples=None, group_bounds=0,
            sensor_samples=None, sensor_bounds=0, current=None, selected=None, restore=False):
    """Pack mount inputs without applying bounds, gathering supports or transforming poses."""
    nenv, groups, _ = xpos.shape
    sensors = len(site_pos)

    def pose(pos, quat, shape):
        if pos.shape != (*shape, 3) or quat.shape != (*shape, 4):
            raise ValueError('expected matching xyz and wxyz poses')
        if pos.dtype != np.float32 or quat.dtype != np.float32:
            raise TypeError('mount poses must be float32')
        return np.concatenate((pos, quat), axis=-1)

    nominal = np.broadcast_to(pose(site_pos, site_quat, (sensors,)), (nenv, sensors, 7))
    support = pose(xpos, xquat, (nenv, groups))
    ids = np.asarray(group_ids)
    if ids.shape != (sensors,) or ids.dtype.kind not in 'iu' or not ((ids >= 0) & (ids < groups)).all():
        raise ValueError('expected one valid group index per sensor')
    selected = np.ones(nenv, bool) if selected is None else np.asarray(selected)
    restore = np.broadcast_to(restore, (nenv,))
    if selected.shape != (nenv,) or selected.dtype != bool or restore.dtype != bool:
        raise ValueError('expected boolean environment masks')
    if current is None and restore.any():
        raise ValueError('restore requires current poses')
    history = nominal if current is None else pose(*current, (nenv, sensors))
    active = selected & ~restore
    samples = np.zeros((nenv, groups + sensors, 6), np.float32)
    limits = np.zeros((groups + sensors, 6, 2), np.float32)
    if active.any():
        for rows, unit, bounds in ((slice(None, groups), group_samples, group_bounds),
                                   (slice(groups, None), sensor_samples, sensor_bounds)):
            if unit is None or unit.shape != samples[:, rows].shape or unit.dtype != np.float32:
                raise ValueError('expected float32 samples (E,N,6)')
            if not ((unit[active] >= 0) & (unit[active] <= 1)).all():
                raise ValueError('selected samples must be in [0,1]')
            samples[:, rows] = unit
            limits[rows] = bounds
        if not np.isfinite(limits).all() or not (limits[..., 0] <= limits[..., 1]).all():
            raise ValueError('expected finite ordered bounds')
    return MountData(nominal, history, support, samples, np.broadcast_to(limits[..., 0], samples.shape),
                     np.broadcast_to(limits[..., 1], samples.shape), np.broadcast_to(ids, (nenv, sensors)),
                     selected, restore, np.empty_like(nominal))


def _errors(cx, samples, low, high):
    values = cx.binary('sub', high, low)
    cx.issue('mul', values, values, samples)
    cx.issue('add', values, low, values)
    endpoint = cx.binary('ge', samples, 1.)
    cx.issue('copy_if', values, high, endpoint)
    cx.release(endpoint)
    axis, angle = emit_normalize3(cx, values.cols(3, 3))
    turn = _math.emit_axis_angle_to_quat(cx, axis, angle)
    result = cx.temp(samples.shape[0], 7)
    cx.issue('copy', result.cols(0, 3), values.cols(0, 3))
    cx.issue('copy', result.cols(3, 4), turn)
    for tile in (values, axis, angle, turn):
        cx.release(tile)
    return result


def _gather(cx, ids, errors, support):
    sensors = ids.shape[0]
    shared, world = cx.temp(sensors, 7), cx.temp(sensors, 7)
    mask = cx.temp(sensors, 7)
    for group in range(support.shape[0]):
        if group:
            match = cx.binary('ge', ids, group)
            for col in range(7):
                cx.issue('copy', mask.cols(col), match)
            cx.release(match)
        for sensor in range(sensors):
            for target, source in ((shared, errors), (world, support)):
                dest, row = target.rows(sensor, 1), source.rows(group, 1)
                if group:
                    cx.issue('copy_if', dest, row, mask.rows(sensor, 1))
                else:
                    cx.issue('copy', dest, row)
    cx.release(mask)
    return shared, world


def _compose(cx, parent, child):
    quat = parent.cols(3, 4)
    offset = _math.emit_rotate(cx, child.cols(0, 3), quat)
    turn = _math.emit_quat_mul(cx, quat, child.cols(3, 4))
    result = cx.temp(*parent.shape)
    cx.issue('add', result.cols(0, 3), parent.cols(0, 3), offset)
    cx.issue('copy', result.cols(3, 4), turn)
    cx.release(offset)
    cx.release(turn)
    return result


def _keep_identity(cx, dest, original, *vectors):
    total = cx.temp(dest.shape[0], 1)
    cx.issue('fill', total, total, 0.)
    for vector in vectors:
        magnitudes = cx.binary('abs', vector)
        length = cx.temp(vector.shape[0], 1)
        cx.issue('sum_cols', length, magnitudes)
        cx.issue('add', total, total, length)
        cx.release(magnitudes)
        cx.release(length)
    zero = cx.binary('le', total, 0.)
    for col in range(dest.shape[1]):
        cx.issue('copy_if', dest.cols(col), original.cols(col), zero)
    cx.release(total)
    cx.release(zero)


def _expand_flag(cx, flag, mask):
    flags = cx.temp(mask.shape[0], 1, nl.int32)
    for row in range(mask.shape[0]):
        cx.issue('copy', flags.rows(row, 1), flag)
    for col in range(mask.shape[1]):
        cx.issue('copy', mask.cols(col), flags)
    cx.release(flags)


def emit(cx, model, constants):
    fields = cx.fields
    nominal, support = fields['nominal'], fields['support']
    sensors = nominal.shape[0]
    errors = _errors(cx, fields['samples'], fields['low'], fields['high'])
    shared, parent = _gather(cx, fields['group_ids'], errors, support)
    independent = errors.rows(support.shape[0], sensors)
    inner = _compose(cx, nominal, independent)
    local = _compose(cx, shared, inner)
    cx.release(inner)
    _keep_identity(cx, local.cols(0, 3), nominal.cols(0, 3), shared.cols(4, 3),
                   shared.cols(0, 3), independent.cols(0, 3))
    _keep_identity(cx, local.cols(3, 4), nominal.cols(3, 4), shared.cols(4, 3), independent.cols(4, 3))
    cx.release(shared)
    cx.release(errors)
    mask = cx.temp(sensors, 7, nl.int32)
    _expand_flag(cx, fields['restore'], mask)
    cx.issue('copy_if', local, nominal, mask)
    _expand_flag(cx, fields['selected'], mask)
    committed = cx.select(mask, local, fields['current'])
    cx.release(mask)
    cx.release(local)
    fields['current'] = committed
    fields['world'] = _compose(cx, parent, committed)
    cx.release(parent)


def build(m, G=1):
    """Static standalone dimensions are (sensor count, support count)."""
    if not isinstance(m, tuple):
        return m.cache((__name__, G), lambda: build((m.nsensor, m.nbody), G))
    sensors, groups = m
    if sensors < 1 or groups < 1:
        raise ValueError('expected nonempty mount and support sets')
    cx = _conv.Context(G)
    shapes = ((sensors, 7), (sensors, 7), (groups, 7), *((groups + sensors, 6),) * 3,
              (sensors, 1), (1, 1), (1, 1))
    types = (np.float32,) * 6 + (np.int32,) * 3
    for name, shape, dtype in zip(BINDING.reads, shapes, types, strict=True):
        cx.fields[name] = cx.temp(*shape, nl.int32 if dtype == np.int32 else nl.float32)
    emit(cx, m, ())
    targets = tuple(cx.fields[name].slot for name in BINDING.writes)
    slots, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(nominal, current, support, samples, low, high, group_ids, selected, restore):
        args = (nominal, current, support, samples, low, high, group_ids, selected, restore)
        tiles = [nl.ndarray(shape, dtypes[num], buffer=nl.sbuf) for num, shape in enumerate(slots)]
        for num, arg in enumerate(args):
            nisa.dma_copy(dst=tiles[num], src=arg)
        _conv.execute_ops(tiles, ops)
        outputs = tuple(nl.ndarray(slots[num], nl.float32, buffer=nl.shared_hbm) for num in targets)
        for index, num in enumerate(targets):
            nisa.dma_copy(dst=outputs[index], src=tiles[num])
        return outputs

    cx.instructions['DMA'] = len(types) + len(targets)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, slots[:len(types)], types)
