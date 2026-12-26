"""Resident drum sampling and ordered cable projections over a physical interval."""

from bisect import bisect_left
from collections import namedtuple
from dataclasses import dataclass, field
from itertools import pairwise

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.cable.core.cable_tension_limit import kernel as cable_tension_limit
from neuron_sim.cable.supports.cable_reel_substeps.static import BINDING
from neuron_sim.types import make_data_class

CableReelSubsteps = namedtuple('CableReelSubsteps', BINDING.writes)
_Data = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))


@dataclass(frozen=True)
class ReelSpec:
    nnode: int
    edges: tuple
    times: tuple
    step: float
    substeps: int
    iterations: int
    _kernels: dict = field(default_factory=dict, init=False, compare=False, repr=False)

    def cache(self, key, factory):
        if key not in self._kernels:
            self._kernels[key] = factory()
        return self._kernels[key]


def _sample(cx, times, time, target):
    fields = cx.fields
    command = fields['command']
    right = bisect_left(times, time)
    end = command.cols(right)
    if time == times[right]:
        cx.issue('copy', target, end)
    else:
        start = command.cols(right - 1) if right else fields['length']
        left = times[right - 1] if right else np.float32(0)
        fraction = (time - left) / (times[right] - left)
        cx.issue('sub', target, end, start)
        cx.issue('scale', target, target, float(fraction))
        cx.issue('add', target, start, target)
    lower, upper = fields['min_length'], fields['max_length']
    mask = cx.binary('greater', lower, target)
    cx.issue('copy_if', target, lower, mask)
    cx.issue('greater', mask, target, upper)
    cx.issue('copy_if', target, upper, mask)
    cx.release(mask)


def emit(cx, model):
    fields = cx.fields
    initial = previous = fields['length']
    rows = initial.shape[0]
    step = cx.binary('fill', initial.rows(0, 1), model.step)
    totals = cx.binary('fill', initial, 0.)
    weights = fields['inv_mass']
    for edge, (start, end) in enumerate(model.edges):
        cx.issue('add', totals.rows(edge, 1), weights.rows(start, 1), weights.rows(end, 1))
    fields['no_response'] = cx.binary('le', totals, 0.)
    cx.release(totals)
    fields['work'] = cx.binary('fill', initial, 0.)
    histories = [cx.temp(model.substeps * rows, 1) for _ in range(4)]
    fields.update(zip(BINDING.writes[-4:], histories, strict=True))
    for index in range(model.substeps):
        available, change, tension, work = (tile.rows(index * rows, rows) for tile in histories)
        _sample(cx, model.times, np.float32(index + 1) / np.float32(model.substeps), available)
        cx.issue('sub', change, available, previous)
        cx.fields = dict(initial_position=fields['position'], initial_velocity=fields['velocity'],
                         inv_mass=weights, external_force=fields['external_force'], dt=step, max_length=available)
        cable_tension_limit.emit(cx, model.edges, model.iterations)
        projected, cx.fields = cx.fields, fields
        cx.release(projected['predicted_position'])
        for name in ('position', 'velocity', 'reaction'):
            if index:
                cx.release(fields[name])
            fields[name] = projected[name]
        cx.issue('copy', tension, projected['tension'])
        cx.issue('neg', work, tension)
        cx.issue('mul', work, work, change)
        cx.issue('add', fields['work'], fields['work'], work)
        if index + 1 < model.substeps:
            cx.release(projected['tension'])
        previous = available
    cx.release(step)
    fields.update(length=cx.binary('copy', previous), actual_change=cx.binary('sub', previous, initial),
                  tension=projected['tension'])


def build(model, G=1):
    nodes, edges = model.nnode, max(1, len(model.edges))
    sizes = ((nodes, 3), (nodes, 3), (nodes, 1), (edges, 1), (edges, len(model.times)),
             (edges, 1), (edges, 1), (nodes, 3))
    cx = _conv.Context(G)
    for name, shape in zip(BINDING.reads, sizes, strict=True):
        cx.fields[name] = cx.temp(*shape)
    emit(cx, model)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(sizes) + len(outputs)

    @nki.jit
    def kernel(position, velocity, inv_mass, length, command, min_length, max_length, external_force):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        inputs = (position, velocity, inv_mass, length, command, min_length, max_length, external_force)
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                        cx.slot_bytes, kernel, shapes[:len(sizes)])


def bind(position, velocity, inv_mass, edges, length, command, min_length, max_length,
         external_force, dt, substeps, iterations, knot_times=None):
    if position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape:
        raise ValueError('expected matching (nenv, nnode, 3) states')
    if position.dtype != np.float32 or velocity.dtype != position.dtype:
        raise ValueError('expected float32 states')
    nenv, nodes = position.shape[:2]
    edges = np.asarray(edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in 'iu':
        raise ValueError('expected integer (nedge, 2) edges')
    if any(not 0 <= node < nodes for node in edges.flat):
        raise ValueError('node index out of range')
    for value, minimum in ((substeps, 1), (iterations, 0)):
        if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value < minimum:
            raise ValueError('expected positive integer substeps and nonnegative integer iterations')
    step = np.asarray(dt, np.float32) / np.float32(substeps)
    if step.ndim or not 0 < step < np.inf:
        raise ValueError('expected finite positive scalar dt')
    weights = np.broadcast_to(np.asarray(inv_mass, np.float32), (nenv, nodes))
    if any(not 0 <= weight < np.inf for weight in weights.flat):
        raise ValueError('expected finite nonnegative inverse masses')
    force = np.broadcast_to(np.asarray(external_force, np.float32), position.shape)
    command = np.asarray(command, np.float32)
    if not command.ndim:
        command = command.reshape(1)
    count = command.shape[-1]
    if knot_times is None:
        knot_times = [index / count for index in range(1, count + 1)]
    times = np.asarray(knot_times, np.float32)
    if (not count or times.shape != (count,) or times[-1] != 1 or times[0] <= 0
            or not all(left < right for left, right in pairwise(times))):
        raise ValueError('expected increasing knot fractions in (0, 1] ending at 1')
    shape = (nenv, len(edges))
    initial, lower, upper = (np.broadcast_to(np.asarray(value, np.float32), shape)
                             for value in (length, min_length, max_length))
    command = np.broadcast_to(command, (*shape, count))
    if not all(np.isfinite(value).all() for value in (initial, lower, upper, command)):
        raise ValueError('expected finite lengths, bounds and command')
    bounds = zip(lower.flat, initial.flat, upper.flat, strict=True)
    if not all(0 <= low <= value <= high for low, value, high in bounds):
        raise ValueError('expected 0 <= min_length <= length <= max_length')
    if not len(edges):
        initial = lower = upper = np.zeros((nenv, 1), np.float32)
        command = np.zeros((nenv, 1, count), np.float32)
    model = ReelSpec(nodes, tuple(map(tuple, edges.tolist())), tuple(times), float(step),
                     int(substeps), int(iterations))
    histories = {name: np.empty((nenv, substeps, initial.shape[1]), np.float32) for name in BINDING.writes[-4:]}
    data = _Data(nenv, position.dtype, position, velocity, weights, initial, command, lower, upper, force,
                 actual_change=np.empty_like(initial), tension=np.empty_like(initial), work=np.empty_like(initial),
                 reaction=np.empty_like(position), no_response=np.empty_like(initial, dtype=bool), **histories)
    return model, data


def unpack(model, data):
    return CableReelSubsteps(*(getattr(data, name) if name in ('position', 'velocity', 'reaction')
                               else getattr(data, name)[..., :len(model.edges)] for name in BINDING.writes))


def run(position, velocity, inv_mass, edges, length, command, min_length, max_length,
        external_force, dt, substeps, iterations, knot_times=None):
    model, data = bind(position, velocity, inv_mass, edges, length, command, min_length, max_length,
                       external_force, dt, substeps, iterations, knot_times)
    if position.size:
        data, _ = _conv.run_segment(model, data, BINDING.segment)
    return unpack(model, data)
