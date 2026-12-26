"""Runtime rectangular drive maps, with one independent lookup per actuator."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives import prim_recip
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('drive_calibration_map',
                  ('actuator_moment', 'qvel', 'command', 'map_id', 'speed_axis', 'command_axis', 'torque', 'loss',
                   'valid'), ('actuator_velocity', 'actuator_force', 'loss_power', 'qfrc_actuator'))
_Data = make_data_class(BINDING.reads + BINDING.writes)


class MapSpec(NamedTuple):
    nu: int
    nv: int
    nmap: int
    ns: int
    nc: int


class CalibrationResult(NamedTuple):
    actuator_velocity: np.ndarray
    actuator_force: np.ndarray
    loss_power: np.ndarray
    qfrc_actuator: np.ndarray


def bind(actuator_moment, qvel, command, map_id, speed_axis, command_axis, torque, loss, valid=True):
    """Validate the shared maps and expose them as runtime batch inputs."""
    tables = speed_axis, command_axis, torque, loss
    if any(value.dtype != np.float32 for value in (actuator_moment, qvel, command, *tables)):
        raise ValueError('expected float32 inputs')
    nenv, nu, nv = actuator_moment.shape
    nmap, ns, nc = torque.shape
    if qvel.shape != (nenv, nv) or command.shape != (nenv, nu):
        raise ValueError('inconsistent drive dimensions')
    if (not nmap or min(ns, nc) < 2 or speed_axis.shape != (nmap, ns)
            or command_axis.shape != (nmap, nc) or loss.shape != torque.shape):
        raise ValueError('inconsistent calibration maps')
    for axis in (speed_axis, command_axis):
        if not np.isfinite(axis).all() or np.any(axis[:, 1:] <= axis[:, :-1]):
            raise ValueError('expected finite increasing knots')
    if np.isinf(torque).any() or np.isinf(loss).any() or np.any(loss < 0):
        raise ValueError('infinite sample or negative loss')
    valid = np.broadcast_to(valid, command.shape)
    map_id = np.broadcast_to(map_id, command.shape)
    if valid.dtype != np.bool_ or map_id.dtype.kind not in 'iu':
        raise ValueError('expected boolean valid and integer map_id')
    if np.any(valid & ((map_id < 0) | (map_id >= nmap))):
        raise ValueError('map_id out of range')
    if not np.isfinite(command[valid]).all():
        raise ValueError('nonfinite command')
    data = _Data(nenv, np.float32, actuator_moment, qvel, command, map_id,
                 *(np.broadcast_to(table, (nenv, *table.shape)) for table in tables), valid,
                 *(np.empty_like(command) for _ in range(3)), np.empty_like(qvel))
    return MapSpec(nu, nv, nmap, ns, nc), data


def _execute(slots, ops):
    for instruction in ops:
        kind, dest, left, right = instruction
        if kind == 'gather':
            dst = _conv._view(slots, dest)
            src = _conv._view(slots, left)
            indices = _conv._view(slots, right)
            for group in range(dst.shape[1]):
                nisa.nc_n_gather(dst=dst[:, group, :, :], data=src[:, group, 0, :],
                                 indices=indices[:, group, :, :])
        elif kind == 'load_sum':
            src = _conv._view(slots, left).permute((0, 1, 3, 2))
            nisa.tensor_reduce(dst=_conv._view(slots, dest), data=src, op=nl.add, axis=(3,),
                               engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def _gather(cx, table, indices):
    result = cx.temp(*indices.shape)
    cx.ops.append(('gather', result.ref(), table.ref(), indices.ref()))
    cx.instructions['GpSimd'] += cx.G
    return result


def _interval(cx, axis, size, ids, query):
    """Collapse clipped and exact coordinates to a single sample address."""
    base = cx.binary('scale', ids, float(size))
    indices = cx.temp(ids.shape[0], size, nl.uint32)
    for index in range(size):
        cx.issue('offset', indices.cols(index), base, float(index))
    cx.release(base)
    knots = _gather(cx, axis, indices)
    cx.release(indices)
    lower = cx.binary('fill', query, 0.)
    start = cx.binary('copy', knots.cols(0))
    end = cx.binary('copy', knots.cols(1))
    for index in range(1, size - 1):
        beyond = cx.binary('greater', query, knots.cols(index))
        cx.issue('add', lower, lower, beyond)
        cx.issue('copy_if', start, knots.cols(index), beyond)
        cx.issue('copy_if', end, knots.cols(index + 1), beyond)
        cx.release(beyond)
    cx.release(knots)
    above = cx.binary('greater', query, start)
    below = cx.binary('greater', end, query)
    upper = cx.binary('add', lower, above)
    first = cx.select(below, lower, upper)
    cx.release(lower)
    inside = cx.binary('mul', above, below)
    cx.release(above)
    cx.release(below)
    point = cx.select(inside, query, start)
    cx.release(inside)
    cx.issue('sub', point, point, start)
    cx.issue('sub', end, end, start)
    cx.release(start)
    weight = prim_recip.emit_div(cx, point, end)
    cx.release(point)
    cx.release(end)
    complement = cx.binary('fill', weight, 1.)
    cx.issue('sub', complement, complement, weight)
    return (first, upper), (complement, weight)


def _blend(cx, left, right, weights):
    result = cx.binary('mul', left, weights[0])
    term = cx.binary('mul', right, weights[1])
    cx.issue('add', result, result, term)
    cx.release(term)
    return result


def emit(cx, model):
    fields = cx.fields
    valid = fields['valid']
    moment = cx.temp(model.nu, model.nv)
    cx.issue('fill', moment, moment, 0.)
    for column in range(model.nv):
        cx.issue('copy_if', moment.cols(column), fields['actuator_moment'].cols(column), valid)
    products = cx.binary('mul_rows', moment, fields['qvel'])
    speed = fields['actuator_velocity']
    cx.issue('sum_cols', speed, products)
    cx.release(products)
    raw_ids = cx.binary('copy', fields['map_id'])
    ids = cx.select(valid, raw_ids, 0.)
    cx.release(raw_ids)
    request = cx.select(valid, fields['command'], 0.)
    rows, speed_weights = _interval(cx, fields['speed_axis'], model.ns, ids, speed)
    cols, command_weights = _interval(cx, fields['command_axis'], model.nc, ids, request)
    cx.release(request)
    cx.issue('scale', ids, ids, float(model.ns))
    corners = cx.temp(model.nu, 4, nl.uint32)
    for row_index, row in enumerate(rows):
        cx.issue('add', row, ids, row)
        cx.issue('scale', row, row, float(model.nc))
        for col_index, col in enumerate(cols):
            cx.issue('add', corners.cols(2 * row_index + col_index), row, col)
    for tile in (ids, *rows, *cols):
        cx.release(tile)
    for name, output in [('torque', 'actuator_force'), ('loss', 'loss_power')]:
        samples = _gather(cx, fields[name], corners)
        low = _blend(cx, samples.cols(0), samples.cols(1), command_weights)
        high = _blend(cx, samples.cols(2), samples.cols(3), command_weights)
        cx.release(samples)
        value = _blend(cx, low, high, speed_weights)
        cx.issue('fill', fields[output], fields[output], 0.)
        cx.issue('copy_if', fields[output], value, valid)
        for tile in (low, high, value):
            cx.release(tile)
    for tile in (corners, *speed_weights, *command_weights):
        cx.release(tile)
    for column in range(model.nv):
        component = moment.cols(column)
        cx.issue('mul', component, component, fields['actuator_force'])
    cx.ops.append(('load_sum', fields['qfrc_actuator'].ref(), moment.ref(), None))
    cx.instructions['Vector'] += 1
    cx.release(moment)


def build(m: MapSpec, G=1):
    nu, nv, nmap, ns, nc = m
    if min(nu, nv, nmap) < 1 or min(ns, nc) < 2:
        raise ValueError('expected nonempty drive dimensions and at least two knots')
    cx = _conv.Context(G)
    sizes = ((nu, nv), (1, nv), (nu, 1), (nu, 1), (1, nmap * ns), (1, nmap * nc),
             (1, nmap * ns * nc), (1, nmap * ns * nc), (nu, 1), (nu, 1), (nu, 1), (nu, 1), (nv, 1))
    for name, shape in zip(BINDING.reads + BINDING.writes, sizes, strict=True):
        cx.fields[name] = cx.temp(*shape, nl.int32 if name in ('map_id', 'valid') else nl.float32)
    emit(cx, m)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(sizes)

    @nki.jit
    def kernel(actuator_moment, qvel, command, map_id, speed_axis, command_axis, torque, loss, valid):
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        inputs = (actuator_moment, qvel, command, map_id, speed_axis, command_axis, torque, loss, valid)
        for index in range(9):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        _execute(slots, ops)
        outputs = [nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm) for index in range(9, 13)]
        for index in range(4):
            nisa.dma_copy(dst=outputs[index], src=slots[9 + index])
        return outputs[0], outputs[1], outputs[2], outputs[3]

    inputs = tuple(np.int32 if name in ('map_id', 'valid') else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:9], inputs)


def run(actuator_moment, qvel, command, map_id, speed_axis, command_axis, torque, loss, valid=True):
    spec, data = bind(actuator_moment, qvel, command, map_id, speed_axis, command_axis, torque, loss, valid)
    result = build(spec).simulate(data)
    if not np.isfinite(result.actuator_velocity).all():
        raise ValueError('nonfinite lookup coordinate')
    if np.isnan(result.actuator_force).any() or np.isnan(result.loss_power).any():
        raise ValueError('missing calibration sample')
    return CalibrationResult(*(getattr(result, name) for name in BINDING.writes))
