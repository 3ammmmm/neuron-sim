"""One resident axial material update followed by ordered XPBD projections."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.pbd.core.pbd_compliant_step import kernel as compliant
from neuron_sim.pbd.material.pbd_distance_plastic.kernel import _require, _Scratch
from neuron_sim.pbd.material.pbd_volume_relaxation.kernel import _clip, _fraction, _release
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding

BINDING = Binding('pbd_axial_creep',
                  ('timestep', 'position', 'velocity', 'acceleration', 'inv_mass', 'valid', 'constraint_valid',
                   'original_length', 'compliance', 'material_id', 'stress', 'threshold', 'creep_time', 'min_ratio',
                   'max_ratio', 'duration', 'old_id', 'old_endpoints', 'old_original', 'rest_length',
                   'accumulated_creep'),
                  ('predicted_position', 'position', 'velocity', 'multiplier', 'material_id', 'history_endpoints',
                   'original_length', 'rest_length', 'accumulated_creep', 'bad_env'))
_INT = ('valid', 'constraint_valid', 'material_id', 'old_id', 'old_endpoints', 'history_endpoints', 'bad_env')
_VECTORS = ('position', 'velocity', 'acceleration', 'predicted_position')


class AxialCreepHistory(NamedTuple):
    material_id: np.ndarray
    endpoints: np.ndarray
    original_length: np.ndarray
    rest_length: np.ndarray
    accumulated_creep: np.ndarray


class AxialCreepStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray
    history: AxialCreepHistory


def _execute(slots, ops):
    for op, dest, left, right in ops:
        if op in ('same_id', 'same_length'):
            nisa.tensor_tensor(dst=conv._view(slots, dest), data1=conv._view(slots, left),
                               data2=conv._view(slots, right), op=nl.equal,
                               engine=nisa.engine.gpsimd if op == 'same_id' else nisa.vector_engine)
        else:
            conv.execute_ops(slots, ((op, dest, left, right),))


def _match(cx, pairs):
    fields = cx.fields
    endpoints = fields['history_endpoints']
    for edge, pair in enumerate(pairs):
        for side, node in enumerate(sorted(pair)):
            lane = endpoints.rows(edge, 1).cols(side)
            cx.issue('fill', lane, lane, int(node))
    keep = cx.temp(len(pairs), 1)
    cx.ops.append(('same_length', keep.ref(), fields['original_length'].ref(), fields['old_original'].ref()))
    cx.instructions['Vector'] += 1
    for current, old in ((fields['material_id'], fields['old_id']), (endpoints, fields['old_endpoints'])):
        same = cx.temp(*current.shape, nl.int32)
        cx.ops.append(('same_id', same.ref(), current.ref(), old.ref()))
        cx.instructions['GpSimd'] += 1
        for col in range(current.shape[1]):
            cx.issue('mul', keep, keep, same.cols(col))
        cx.release(same)
    return keep


def _check_edges(cx, good, active, previous, baseline, lower, upper):
    fields = cx.fields
    tmp = _Scratch(cx)
    valid = cx.binary('fill', active, 1.)
    for value in (previous, baseline, upper, fields['stress'], fields['creep_time'], fields['threshold'],
                  fields['compliance'], fields['duration']):
        cx.issue('mul', valid, valid, tmp.finite(value))
        tmp.clear()
    step = tmp('mul_rows', tmp('fill', active, 1.), fields['timestep'])
    zero = tmp('fill', active, 0.)
    for check in (tmp('greater', lower, zero), tmp('greater', fields['creep_time'], zero),
                  tmp('le', fields['min_ratio'], 1.), tmp('ge', fields['max_ratio'], 1.),
                  tmp('ge', baseline, 0.), tmp('ge', fields['compliance'], 0.),
                  tmp('ge', fields['duration'], 0.), tmp('ge', fields['threshold'], 0.)):
        cx.issue('mul', valid, valid, check)
    for left, right in ((lower, previous), (previous, upper), (fields['duration'], step)):
        cx.issue('copy_if', valid, zero, tmp('greater', left, right))
    _require(cx, good, tmp.select(active, valid, 1.))
    tmp.clear()
    cx.release(valid)


def _advance(cx, pairs, good):
    fields = cx.fields
    original, rest, total = (fields[name] for name in ('original_length', 'rest_length', 'accumulated_creep'))
    keep = _match(cx, pairs)
    previous = cx.select(keep, rest, original)
    baseline = cx.select(keep, total, 0.)
    cx.release(keep)
    active = cx.binary('copy', fields['constraint_valid'])
    for indices in pairs.T:
        valid = conv.gather_static(cx, fields['valid'], indices)
        cx.issue('mul', active, active, valid)
        cx.release(valid)
    load = cx.select(active, fields['stress'], 0.)
    magnitude = cx.binary('abs', load)
    excess = cx.binary('sub', magnitude, fields['threshold'])
    cx.release(magnitude)
    zero = cx.binary('fill', load, 0.)
    above = cx.binary('greater', excess, zero)
    exposure = cx.select(above, excess, 0.)
    _release(cx, above, excess)
    cx.issue('mul', exposure, exposure, fields['duration'])
    time = cx.select(active, fields['creep_time'], 1.)
    ratio = emit_div(cx, exposure, time, seed=compliant._vector_recip, steps=0)
    _release(cx, time, exposure)
    fraction = _fraction(cx, ratio)
    cx.release(ratio)
    lower = cx.binary('mul', original, fields['min_ratio'])
    upper = cx.binary('mul', original, fields['max_ratio'])
    _check_edges(cx, good, active, previous, baseline, lower, upper)
    tension = cx.binary('greater', load, zero)
    target = cx.select(tension, upper, lower)
    _release(cx, tension, load, zero)
    cx.issue('sub', target, target, previous)
    cx.issue('mul', target, target, fraction)
    cx.release(fraction)
    cx.issue('add', target, previous, target)
    _clip(cx, target, lower, upper)
    _release(cx, lower, upper)
    cx.issue('copy', rest, previous)
    cx.issue('copy_if', rest, target, active)
    cx.issue('sub', target, rest, previous)
    cx.issue('abs', target, target)
    cx.issue('add', target, baseline, target)
    cx.issue('copy', total, baseline)
    cx.issue('copy_if', total, target, active)
    _release(cx, previous, baseline, active, target)


def emit(cx, model, constants):
    pairs, iterations = model
    fields = cx.fields
    tmp = _Scratch(cx)
    step = fields['timestep']
    good = cx.binary('greater', step, tmp('fill', step, 0.))
    cx.issue('mul', good, good, tmp.finite(step))
    mass = fields['inv_mass']
    _require(cx, good, tmp.select(fields['valid'], tmp.all(tmp.finite(mass), tmp('ge', mass, 0.)), 1.))
    tmp.clear()
    if len(pairs):
        _advance(cx, pairs, good)
    else:
        tile = cx.fields['history_endpoints']
        cx.issue('fill', tile, tile, 0)
    compliant.emit(cx, (pairs, iterations, 1), constants)
    for name in ('predicted_position', 'position', 'velocity', 'multiplier'):
        finite = tmp.finite(fields[name])
        for col in range(finite.shape[1]):
            _require(cx, good, finite.cols(col))
        tmp.clear()
    cx.issue('lt', fields['bad_env'], good, 1.)
    cx.release(good)


def build(endpoints, nparticle, iterations, G=1):
    pairs = np.asarray(endpoints)
    if (pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype.kind not in 'iu'
            or (pairs < 0).any() or (pairs >= nparticle).any()):
        raise ValueError('expected in-range endpoint pairs')
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    cx = conv.Context(G)
    for name in dict.fromkeys((*BINDING.reads, *BINDING.writes)):
        rows = nparticle if name in (*_VECTORS, 'valid', 'inv_mass') else max(1, len(pairs))
        width = 3 if name in _VECTORS else 2 if name.endswith('endpoints') else 1
        if name in ('timestep', 'bad_env'):
            rows = 1
        cx.fields[name] = cx.temp(rows, width, nl.int32 if name in _INT else nl.float32)
    emit(cx, (pairs, int(iterations)), ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(BINDING.reads) + len(outputs)

    @nki.jit
    def axial_kernel(timestep, position, velocity, acceleration, inv_mass, valid, constraint_valid,
                     original_length, compliance, material_id, stress, threshold, creep_time, min_ratio,
                     max_ratio, duration, old_id, old_endpoints, old_original, rest_length, accumulated_creep):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        inputs = (timestep, position, velocity, acceleration, inv_mass, valid, constraint_valid,
                  original_length, compliance, material_id, stress, threshold, creep_time, min_ratio,
                  max_ratio, duration, old_id, old_endpoints, old_original, rest_length, accumulated_creep)
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        _execute(slots, ops)
        result = [nl.ndarray(shapes[slot], dtype=dtypes[slot], buffer=nl.shared_hbm) for slot in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=slots[slot])
        return (result[0], result[1], result[2], result[3], result[4], result[5], result[6], result[7],
                result[8], result[9])

    types = tuple(np.int32 if name in _INT else np.float32 for name in BINDING.reads)
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       axial_kernel, shapes[:len(types)], types)


def bind(timestep, position, velocity, acceleration, inv_mass, original_length, compliance, endpoints, valid,
         constraint_valid, iterations, material_id, stress, threshold, creep_time, min_ratio, max_ratio, *,
         duration=None, history=None):
    """Pack the reference's shared topology and optional history as physical kernel inputs."""
    env, nodes = valid.shape
    kernel = build(endpoints, nodes, iterations)
    step = np.asarray(timestep, np.float32)
    if step.ndim or not np.isfinite(step) or step <= 0:
        raise ValueError('expected positive finite scalar timestep')
    if duration is None:
        duration = np.broadcast_to(step, original_length.shape)
    if history is None:
        history = AxialCreepHistory(material_id, endpoints, original_length, original_length,
                                    np.zeros_like(original_length))
    if history.endpoints.shape != endpoints.shape:
        raise ValueError('incompatible history endpoints')
    old_pairs = np.broadcast_to(history.endpoints, (env, len(endpoints), 2))
    inputs = (np.broadcast_to(step, (env,)), position, velocity, acceleration, inv_mass, valid, constraint_valid,
              original_length, compliance, material_id, stress, threshold, creep_time, min_ratio, max_ratio, duration,
              history.material_id, old_pairs, history.original_length, history.rest_length, history.accumulated_creep)
    data = SimpleNamespace(nenv=env)
    for name, value, shape in zip(BINDING.reads, inputs, kernel.shapes, strict=True):
        rows = nodes if name in (*_VECTORS, 'inv_mass', 'valid') else len(endpoints)
        tail = (rows, shape[-1]) if shape[-1] > 1 else (rows,)
        if value.shape != ((env,) if name == 'timestep' else (env, *tail)):
            raise ValueError(f'invalid shape for {name}')
        if name in ('valid', 'constraint_valid'):
            if value.dtype != bool:
                raise TypeError(f'expected bool {name}')
        elif name in _INT:
            if value.dtype.kind not in 'iu' or (value < -2147483648).any() or (value > 2147483647).any():
                raise ValueError(f'expected int32 range for {name}')
        elif value.dtype != np.float32:
            raise TypeError(f'expected float32 {name}')
        if not rows and name != 'timestep':
            value = np.zeros((env, *shape[2:]), value.dtype)
        setattr(data, name, value)
    return kernel, data


def unpack(batches, nenv, endpoints, material_id):
    values = [np.concatenate(parts)[:nenv, 0] for parts in zip(*batches, strict=True)]
    if values[-1].any():
        raise ValueError('invalid active creep parameters, history or particle state')
    multiplier, ids, pairs, original, rest, total = (tile[:, :len(endpoints)] for tile in values[3:-1])
    history = AxialCreepHistory(ids[..., 0].astype(material_id.dtype), pairs[0].astype(endpoints.dtype),
                                original[..., 0], rest[..., 0], total[..., 0])
    return AxialCreepStep(*values[:3], multiplier[..., 0], history)


def pbd_axial_creep(timestep, position, velocity, acceleration, inv_mass, original_length, compliance, endpoints,
                    valid, constraint_valid, iterations, material_id, stress, threshold, creep_time, min_ratio,
                    max_ratio, *, duration=None, history=None):
    kernel, data = bind(timestep, position, velocity, acceleration, inv_mass, original_length, compliance, endpoints,
                        valid, constraint_valid, iterations, material_id, stress, threshold, creep_time, min_ratio,
                        max_ratio, duration=duration, history=history)
    if not data.nenv:
        pairs = np.asarray([sorted(pair) for pair in endpoints], dtype=endpoints.dtype).reshape(-1, 2)
        state = AxialCreepHistory(material_id.copy(), pairs, original_length.copy(),
                                  original_length.copy(), original_length.copy())
        return AxialCreepStep(position.copy(), position.copy(), velocity.copy(), compliance.copy(), state)
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    return unpack(batches, data.nenv, endpoints, material_id)
