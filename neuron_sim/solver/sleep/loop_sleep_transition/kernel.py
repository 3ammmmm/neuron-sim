"""Rebuild the live joint graph and commit one sleep step in a single launch."""

from math import prod
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.flags import bit
from neuron_sim.runtime.layout import field_shapes
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.sleep.island_sleep_update import kernel as island_sleep_update
from neuron_sim.constraint.maximal.maximal_loop_step import kernel as maximal_loop_step
from neuron_sim.solver.sleep.sleep_bridge import kernel as sleep_bridge
from neuron_sim.solver.sleep.sleep_step import kernel as sleep_step
from neuron_sim.solver.sleep.sleep_island_remap import kernel as remap
from neuron_sim.constraint.maximal.maximal_loop_step.static import LoopModel
from neuron_sim.solver.sleep.sleep_step.static import BINDING as SLEEP
from neuron_sim.solver.sleep.sleep_step.static import FIELDS
from neuron_sim.types import Binding, Data, make_data_class


class Transition(NamedTuple):
    data: Data
    joint_id: np.ndarray
    resident: np.ndarray
    cycle: np.ndarray
    closure: np.ndarray
    loop_active: np.ndarray
    joint_island: np.ndarray
    joint_active: np.ndarray


_EXTRA = Transition._fields[1:]
_MASKS = ('permanent', 'switchable')
BINDING = Binding('loop_sleep_transition', tuple(name for name in SLEEP.reads if name != 'valid')
                  + ('joint_id', *_MASKS), SLEEP.writes + ('edges', 'valid', *_EXTRA))
_Exchange = make_data_class(tuple(spec.name for spec in FIELDS) + _MASKS + _EXTRA)


def _declarations(model, joint_id, body_id):
    ids, pairs = np.asarray(joint_id), np.asarray(body_id)
    if ids.ndim != 1 or pairs.shape != (ids.size, 2):
        raise ValueError('expected one body pair per joint ID')
    unique, first, slots = np.unique(ids, return_index=True, return_inverse=True)
    if len(unique) != model.nedge:
        raise ValueError('nedge must count distinct joint IDs')
    ends = np.asarray([sorted(pair) for pair in pairs], dtype=pairs.dtype).reshape(-1, 2)
    graph = LoopModel(model.nbody, ends[first], unique, 0, 0)
    if not np.array_equal(ends, graph.body_id[slots]):
        raise ValueError('conflicting endpoints for repeated joint ID')
    return graph, tuple(map(int, slots))


def _merge(cx, ends, slots):
    fields = cx.fields
    count = len(ends)
    for name in ('resident', 'valid', 'closure', 'cycle', 'loop_active'):
        fields[name] = cx.temp(count, 1, nl.int32)
    resident, valid = fields['resident'], fields['valid']
    for target, source in zip((resident, valid), _MASKS, strict=True):
        cx.issue('fill', target, target, 0)
        for index, slot in enumerate(slots):
            mask = fields[source].rows(index, 1)
            cx.issue('copy_if', target.rows(slot, 1), mask, mask)
    cx.issue('copy_if', valid, resident, resident)
    ids = fields['joint_id']
    fields['joint_id'] = cx.temp(count, 1, nl.int32)
    cx.issue('fill', fields['joint_id'], fields['joint_id'], -1)
    cx.issue('copy_if', fields['joint_id'], ids, valid)
    cx.fields = dict(enabled=valid, closure=fields['closure'], active=fields['cycle'])
    paths = maximal_loop_step._cycles(cx, ends, tuple(range(count)))
    cx.release(paths)
    cx.fields = fields
    remap._issue(cx, 'maximum', fields['loop_active'], resident, fields['cycle'])


def _owners(cx, ends):
    fields = cx.fields
    valid = fields['valid']
    held = sleep_step._mask(cx, 'mask_bits', fields['flags'], 1 << bit('BAD_STATE'))
    committed = sleep_step._mask(cx, 'mul_rows', valid, cx.binary('lt', held, 1))
    for source, target, mask, default in (('body_island', 'joint_island', committed, -1),
                                          ('active', 'joint_active', valid, 0)):
        values = fields[source]
        gathered = cx.temp(len(ends), 1, nl.int32)
        for slot, (left, right) in enumerate(ends):
            remap._issue(cx, 'maximum', gathered.rows(slot, 1), values.rows(left, 1), values.rows(right, 1))
        result = cx.temp(len(ends), 1, nl.int32)
        cx.issue('fill', result, result, default)
        cx.issue('copy_if', result, gathered, mask)
        fields[target] = result
        cx.release(gathered)


def emit(cx, model, ends, slots):
    if ends:
        _merge(cx, ends, slots)
    boundaries = sleep_step.emit(cx, model, ())
    if ends:
        _owners(cx, ends)
    return boundaries


def build(model, joint_id, body_id, G=1):
    graph, slots = _declarations(model, joint_id, body_id)
    return _kernel(model, graph, slots, G)


def _kernel(model, graph, slots, G):
    ends = tuple(tuple(map(int, pair)) for pair in graph.body_id)
    if hasattr(model, 'cache'):
        return model.cache((__name__, G, ends, slots), lambda: _build(model, ends, slots, G))
    return _build(model, ends, slots, G)


def _build(model, ends, slots, group):
    params = np.asarray([model.dt, model.linear_threshold, model.angular_threshold, model.sleep_duration], np.float32)
    if not np.isfinite(params).all() or params[0] <= 0 or min(params[1:]) < 0:
        raise ValueError('expected positive dt and nonnegative finite sleep parameters')
    cx = _conv.Context(group)
    for spec in FIELDS:
        shape = field_shapes(spec, model)[0] or (1,)
        if spec.name in BINDING.reads and prod(shape):
            dtype = nl.float32 if spec.kind == 'real' else nl.int32
            cx.fields[spec.name] = cx.temp(shape[0], prod(shape[1:]), dtype)
    if ends:
        cx.fields['joint_id'] = cx.temp(len(ends), 1, nl.int32)
        for name in _MASKS:
            cx.fields[name] = cx.temp(len(slots), 1, nl.int32)
    reads = tuple(cx.fields)
    count = len(reads)
    start, decision, commit = emit(cx, model, ends, slots)
    before, graph = tuple(cx.ops[:start]), tuple(cx.ops[start:decision])
    timer, after = tuple(cx.ops[decision:commit]), tuple(cx.ops[commit:])
    writes = BINDING.writes if ends else SLEEP.writes
    outputs = tuple(cx.fields[name].slot for name in writes)
    shapes, types = tuple(cx.shapes), tuple(cx.dtypes)
    cx.instructions['DMA'] = count + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')

    @nki.jit
    def kernel(xpos, xquat, qvel, qacc_warmstart, quiet_time, sleeping, body_island, flags, nisland,
               wake_request, xfrc_applied, reset, fixed, qacc, inv_mass, inv_inertia,
               port0=None, port1=None, port2=None, port3=None, port4=None, port5=None, port6=None,
               port7=None, port8=None):
        inputs = (xpos, xquat, qvel, qacc_warmstart, quiet_time, sleeping, body_island, flags, nisland,
                  wake_request, xfrc_applied, reset, fixed, qacc, inv_mass, inv_inertia,
                  port0, port1, port2, port3, port4, port5, port6, port7, port8)
        tiles = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(count):
            nisa.dma_copy(dst=tiles[index], src=inputs[index])
        remap.execute_ops(tiles, before)
        sleep_bridge._execute(tiles, graph)
        island_sleep_update.execute_ops(tiles, timer)
        remap.execute_ops(tiles, after)
        result = []
        for index in outputs:
            output = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=tiles[index])
            result.append(output)
        return tuple(result)

    dtypes = tuple(np.float32 if dtype == nl.float32 else np.int32 for dtype in types[:count])
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:count], dtypes, reads, writes)


def run(model, data, joint_id, body_id, resident, enabled, *, G=1):
    """Run with joint declarations and return state that can feed the next frame."""
    graph, slots = _declarations(model, joint_id, body_id)
    kinds = {'real': np.float32, 'bool': np.bool_, 'int': np.int32}
    values = {}
    for spec in FIELDS:
        if spec.name in ('edges', 'valid'):
            continue
        value = getattr(data, spec.name)
        if value.shape != (data.nenv, *field_shapes(spec, model)[0]) or value.dtype != kinds[spec.kind]:
            raise ValueError(f'invalid sleep field: {spec.name}')
        values[spec.name] = value
    for name, mask in zip(_MASKS, (resident, enabled), strict=True):
        values[name] = np.broadcast_to(mask, (data.nenv, len(slots)))
        if values[name].dtype != np.bool_:
            raise ValueError('expected boolean joint masks')
    shape = data.nenv, model.nedge
    values['edges'] = np.broadcast_to(graph.body_id, (*shape, 2))
    values['valid'] = np.empty(shape, bool)
    values['joint_id'] = np.broadcast_to(graph.joint_id, shape)
    for name in _EXTRA[1:]:
        values[name] = np.empty(shape, np.int32 if name == 'joint_island' else bool)
    exchange = _Exchange(data.nenv, data.dtype, **values)
    result = _kernel(model, graph, slots, G).simulate(exchange)
    state = data.replace(**{name: getattr(result, name) for name in (*SLEEP.writes, 'edges', 'valid')})
    return Transition(state, *(getattr(result, name) for name in _EXTRA))
