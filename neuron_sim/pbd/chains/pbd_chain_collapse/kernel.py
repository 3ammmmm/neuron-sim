"""Resident open-chain contraction and ordered compliant projection."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.pbd.core.pbd_distance.kernel import _normalize
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding


class Model(NamedTuple):
    nodes: int
    requests: int
    iterations: int


class ChainState(NamedTuple):
    node_id: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    mass: np.ndarray
    rest_length: np.ndarray
    compliance: np.ndarray
    multiplier: np.ndarray


class CollapseStep(NamedTuple):
    state: ChainState
    accepted: np.ndarray
    successor: np.ndarray
    transferred_velocity: np.ndarray
    initial_multiplier: np.ndarray
    predicted_position: np.ndarray


BINDING = Binding('pbd_chain_collapse', ('timestep', *ChainState._fields, 'acceleration', 'requests'),
                  (*('new_' + name for name in ChainState._fields), *CollapseStep._fields[1:]))
_INT = {'node_id', 'requests', 'new_node_id', 'accepted', 'successor'}
_VECTOR = {'position', 'velocity', 'acceleration', 'new_position', 'new_velocity', 'transferred_velocity',
           'predicted_position'}


def _inverse(cx, value):
    return emit_recip(cx, value, seed=lambda ctx, tile: ctx.binary('recip_exact', tile), steps=0)


def _live(cx):
    return set(range(len(cx.shapes))) - cx.free


def _release_since(cx, retained):
    for slot in _live(cx) - retained:
        rows, width = cx.shapes[slot][2:]
        cx.release(conv.Tile(slot, 0, rows, 0, width))


def _row(tile, index):
    return tile.rows(index, 1)


def _scale(cx, vector, scalar):
    result = cx.temp(*vector.shape)
    for axis in range(3):
        cx.issue('mul_rows', result.cols(axis), vector.cols(axis), scalar)
    return result


def _overwrite(cx, dst, src, mask):
    for axis in range(dst.shape[1]):
        cx.issue('copy_if', dst.cols(axis), src.cols(axis), mask)


def _neighbor(cx, live, values, right, default=0.):
    """Exclusive scan carrying the nearest live row, skipping arbitrary holes."""
    count, width = values.shape
    result = cx.temp(count, width)
    carry = cx.temp(1, width)
    cx.issue('fill', carry, carry, default)
    for index in (reversed(range(count)) if right else range(count)):
        cx.issue('copy', _row(result, index), carry)
        _overwrite(cx, carry, _row(values, index), _row(live, index))
    cx.release(carry)
    return result


def _id_parts(cx, ids):
    parts = []
    scratch = cx.temp(*ids.shape, nl.int32)
    for mask in (65535, 0x7fff0000):
        cx.issue('mask_bits', scratch, ids, mask)
        parts.append(cx.binary('copy', scratch))
    cx.release(scratch)
    return parts


def _select(cx, model, valid, moving):
    fields = cx.fields
    op = cx.binary
    status = op('add', valid, moving)
    left, right = [_neighbor(cx, valid, status, direction) for direction in (False, True)]
    internal = op('mul', op('ge', left, 1.), op('ge', right, 1.))
    total = op('add', left, right)
    eligible = op('mul', moving, op('mul', internal, op('ge', total, 3.)))
    removed = op('fill', valid, 0.)
    ids = _id_parts(cx, fields['node_id'])
    requests = _id_parts(cx, fields['requests'])
    positive = op('ge', op('copy', fields['requests']), 0.)
    ones = op('fill', valid, 1.)
    cx.issue('fill', fields['accepted'], fields['accepted'], 0.)
    retained = _live(cx)
    for index in range(model.requests):
        match = op('mul_rows', eligible, _row(positive, index))
        for nodes, targets in zip(ids, requests, strict=True):
            wanted = op('mul_rows', ones, _row(targets, index))
            equal = op('le', op('abs', op('sub', nodes, wanted)), 0.)
            cx.issue('mul', match, match, equal)
        accepted = cx.temp(1, 1)
        cx.issue('fill', accepted, accepted, 0.)
        for slot in range(model.nodes):
            cx.issue('add', accepted, accepted, _row(match, slot))
        cx.issue('copy', _row(fields['accepted'], index), accepted)
        cx.issue('add', removed, removed, match)
        blocked = op('add', _neighbor(cx, valid, match, False), _neighbor(cx, valid, match, True))
        cx.issue('mul', eligible, eligible, op('le', op('add', blocked, match), 0.))
        _release_since(cx, retained)
    return removed, op('ge', total, 4.), op('ge', right, 2.)


def _transfer(cx, valid, keep, moving, removed, split):
    fields = cx.fields
    op = cx.binary
    mobile = op('mul', moving, keep)
    mass = fields['new_mass']
    cx.issue('copy', mass, cx.select(keep, fields['mass'], 0.))
    share = cx.select(removed, fields['mass'], 0.)
    cx.issue('copy_if', share, op('scale', share, .5), split)
    velocity = fields['transferred_velocity']
    cx.issue('fill', velocity, velocity, 0.)
    _overwrite(cx, velocity, fields['velocity'], mobile)
    momentum = cx.temp(*velocity.shape)
    incoming = cx.temp(*velocity.shape)
    for axis in range(3):
        cx.issue('mul', momentum.cols(axis), velocity.cols(axis), mass)
        speed = cx.select(removed, fields['velocity'].cols(axis), 0.)
        cx.issue('mul', incoming.cols(axis), speed, share)
    changed = op('fill', valid, 0.)
    for right in (True, False):
        gain = _neighbor(cx, valid, share, right)
        impulse = _neighbor(cx, valid, incoming, right)
        cx.issue('add', changed, changed, gain)
        cx.issue('add', mass, mass, op('mul', mobile, gain))
        cx.issue('add', momentum, momentum, impulse)
    weight = cx.select(mobile, _inverse(cx, cx.select(mobile, mass, 1.)), 0.)
    update = op('mul', mobile, op('greater', changed, op('fill', changed, 0.)))
    for axis in range(3):
        cx.issue('copy_if', velocity.cols(axis), op('mul', momentum.cols(axis), weight), update)
    return mobile, weight


def _links(cx, valid, keep, removed, moving, right_mobile):
    fields = cx.fields
    op = cx.binary
    slots = cx.temp(*valid.shape)
    for index in range(valid.shape[0]):
        cx.issue('fill', _row(slots, index), _row(slots, index), float(index))
    target = cx.select(keep, _neighbor(cx, keep, slots, True, -1.), -1.)
    cx.issue('copy', fields['successor'], target)
    active = op('ge', target, 0.)
    for name in ('rest_length', 'compliance'):
        extra = _neighbor(cx, valid, cx.select(removed, fields[name], 0.), True)
        cx.issue('add', fields['new_' + name], cx.select(active, fields[name], 0.), cx.select(active, extra, 0.))
    unchanged = op('le', _neighbor(cx, valid, removed, True), 0.)
    responsive = op('ge', op('add', moving, right_mobile), 1.)
    inherit = op('mul', active, op('mul', unchanged, responsive))
    cx.issue('copy', fields['initial_multiplier'], cx.select(inherit, fields['multiplier'], 0.))
    cx.issue('copy', fields['new_multiplier'], fields['initial_multiplier'])
    return active


def _project(cx, keep, active, weight, alpha, rounds):
    """Carry the corrected right endpoint to the next live source in chain order."""
    fields = cx.fields
    position = fields['new_position']
    op = cx.binary
    other = _neighbor(cx, keep, weight, True)
    total = op('add', weight, other)
    solve = op('mul', active, op('greater', total, op('fill', total, 0.)))
    inverse = _inverse(cx, cx.select(solve, op('add', total, alpha), 1.))
    carry = cx.temp(1, 3)
    pending = cx.temp(1, 1)
    zero = op('fill', pending, 0.)
    for _ in range(rounds):
        targets = _neighbor(cx, keep, position, True)
        cx.issue('fill', carry, carry, 0.)
        cx.issue('fill', pending, pending, 0.)
        retained = _live(cx)
        for index in range(keep.shape[0]):
            live = _row(keep, index)
            start = _row(position, index)
            receive = op('mul', live, pending)
            _overwrite(cx, start, carry, receive)
            cx.release(receive)
            if index == keep.shape[0] - 1:
                break
            end = _row(targets, index)
            unit = op('sub', start, end)
            length = _normalize(cx, unit)
            enabled = op('mul', _row(solve, index), op('greater', length, zero))
            multiplier = _row(fields['new_multiplier'], index)
            error = op('sub', length, _row(fields['new_rest_length'], index))
            residual = op('add', error, op('mul', _row(alpha, index), multiplier))
            change = op('mul', op('neg', residual), _row(inverse, index))
            cx.issue('copy_if', multiplier, op('add', multiplier, change), enabled)
            correction = [op('mul', change, unit.cols(axis)) for axis in range(3)]
            for side, mass, sign in ((start, weight, 'add'), (end, other, 'sub')):
                factor = _row(mass, index)
                update = op('mul', enabled, op('greater', factor, zero))
                for axis in range(3):
                    value = op(sign, side.cols(axis), op('mul', factor, correction[axis]))
                    cx.issue('copy_if', side.cols(axis), value, update)
            _overwrite(cx, carry, end, live)
            cx.issue('copy_if', pending, _row(active, index), live)
            _release_since(cx, retained)
        cx.release(targets)


def emit(cx, model, constants):
    retained = _live(cx)
    fields = cx.fields
    op = cx.binary
    valid = op('ge', op('copy', fields['node_id']), 0.)
    moving = op('mul', valid, op('greater', fields['mass'], op('fill', valid, 0.)))
    removed, split, right_mobile = _select(cx, model, valid, moving)
    keep = op('sub', valid, removed)
    cx.issue('fill', fields['new_node_id'], fields['new_node_id'], -1.)
    cx.issue('copy_if', fields['new_node_id'], fields['node_id'], keep)
    mobile, weight = _transfer(cx, valid, keep, moving, removed, split)
    active = _links(cx, valid, keep, removed, moving, right_mobile)
    dt = fields['timestep']
    predicted = fields['predicted_position']
    cx.issue('fill', predicted, predicted, 0.)
    _overwrite(cx, predicted, fields['position'], keep)
    speed = op('add', fields['transferred_velocity'], _scale(cx, fields['acceleration'], dt))
    forecast = op('add', predicted, _scale(cx, speed, dt))
    _overwrite(cx, predicted, forecast, mobile)
    cx.issue('copy', fields['new_position'], predicted)
    if model.iterations:
        alpha = op('mul_rows', fields['new_compliance'], _inverse(cx, op('mul', dt, dt)))
        _project(cx, keep, active, weight, alpha, model.iterations)
    displacement = op('sub', fields['new_position'], fields['position'])
    cx.issue('fill', fields['new_velocity'], fields['new_velocity'], 0.)
    _overwrite(cx, fields['new_velocity'], _scale(cx, displacement, _inverse(cx, dt)), mobile)
    _release_since(cx, retained)


def build(m, G=1):
    cx = conv.Context(G)
    for name in (*BINDING.reads, *BINDING.writes):
        rows = max(1, m.requests if name in ('requests', 'accepted') else m.nodes)
        cx.fields[name] = cx.temp(1 if name == 'timestep' else rows, 3 if name in _VECTOR else 1,
                                  nl.int32 if name in _INT else nl.float32)
    emit(cx, m, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(BINDING.reads) + len(outputs)

    @nki.jit
    def collapse_kernel(timestep, node_id, position, velocity, mass, rest_length, compliance, multiplier,
                        acceleration, requests):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((timestep, node_id, position, velocity, mass, rest_length, compliance,
                                       multiplier, acceleration, requests)):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            output = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            result.append(output)
        return tuple(result)

    types = tuple(np.int32 if name in _INT else np.float32 for name in BINDING.reads)
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       collapse_kernel, shapes[:len(types)], types)


def prepare(timestep, state, acceleration, requests, iterations):
    dt = np.asarray(timestep, np.float32)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    ids = state.node_id
    if ids.ndim != 2 or requests.ndim != 2 or len(ids) != len(requests):
        raise ValueError('expected (E,N) slots and (E,R) requests')
    for values in (ids, requests):
        if (values.dtype.kind != 'i' or (values < np.iinfo(np.int32).min).any()
                or (values > np.iinfo(np.int32).max).any()):
            raise ValueError('expected signed IDs representable in int32')
    data = SimpleNamespace(**dict(zip(ChainState._fields, state, strict=True)), acceleration=acceleration,
                           nenv=len(ids), timestep=np.full(len(ids), dt, np.float32), requests=requests)
    for name in BINDING.reads[2:-1]:
        value = getattr(data, name)
        if value.dtype != np.float32 or value.shape != ids.shape + ((3,) if name in _VECTOR else ()):
            raise ValueError(f'expected float32 per-slot {name}')
    for row, row_ids in enumerate(ids):
        slots = np.flatnonzero(row_ids >= 0)
        if (row_ids < -1).any() or len(np.unique(row_ids[slots])) != len(slots):
            raise ValueError('invalid or duplicate node ID')
        for values in (state.mass[row, slots], state.rest_length[row, slots[:-1]], state.compliance[row, slots[:-1]]):
            if not np.isfinite(values).all() or (values < 0).any():
                raise ValueError('expected finite nonnegative masses and edge parameters')
    if not requests.shape[1]:
        data.requests = np.full((len(ids), 1), -1, np.int32)
    if not ids.shape[1]:
        data.node_id = np.full((len(ids), 1), -1, np.int32)
        for name in BINDING.reads[2:-1]:
            setattr(data, name, np.zeros((len(ids), 1, *getattr(data, name).shape[2:]), np.float32))
    return Model(ids.shape[1], requests.shape[1], int(iterations)), data


def unpack(model, nenv, batches):
    arrays = []
    columns = zip(*batches, strict=True) if nenv else [()] * len(BINDING.writes)
    for name, chunks in zip(BINDING.writes, columns, strict=True):
        width = 3 if name in _VECTOR else 1
        rows = model.requests if name == 'accepted' else model.nodes
        if nenv:
            array = np.concatenate(chunks).reshape(-1, max(1, rows), width)[:nenv, :rows]
        else:
            array = np.empty((0, rows, width), np.int32 if name in _INT else np.float32)
        arrays.append(array if width == 3 else array[..., 0])
    arrays[7] = arrays[7].astype(bool)
    return CollapseStep(ChainState(*arrays[:7]), *arrays[7:])


def pbd_chain_collapse(timestep, state, acceleration, requests, iterations):
    model, data = prepare(timestep, state, acceleration, requests, iterations)
    kernel = build(model)
    return unpack(model, data.nenv, [kernel.simulate_batch(*args) for args in kernel.batches(data)])
