"""Moving-frame recovery on explicit maximal-coordinate sleep state ports."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.primitives.prim_trig import emit_atan2
from neuron_sim.types import Binding

_STATE = ('world_pos', 'world_quat', 'qvel', 'qacc_warmstart', 'sleeping')
_PARAMS = ('dt', 'linear_limit', 'angular_limit', 'acceleration_limit', 'angular_acceleration_limit')
_INT = {'sleeping', 'members', 'selected', 'previous_support', 'support', 'reason', 'wake', 'first_awake'}
BINDING = Binding('sleep_moving_frame', _STATE + (
    'members', 'selected', 'previous_support', 'support', 'xpos', 'xquat', 'previous_qvel',
    'local_pos', 'local_quat', 'local_qvel', 'xfrc_applied', *_PARAMS),
    _STATE + ('activity', 'acceleration', 'reason', 'wake', 'first_awake'))


class Dimensions(NamedTuple):
    nbody: int
    nisland: int
    nsupport: int


class MovingFrame(NamedTuple):
    state: tuple
    activity: np.ndarray
    acceleration: np.ndarray
    reason: np.ndarray
    wake: np.ndarray
    first_awake: np.ndarray


def _repeat(cx, column, width):
    out = cx.temp(column.shape[0], width)
    for index in range(width):
        cx.issue('copy', out.cols(index), column)
    return out


def _transpose(cx, tile):
    rows, cols = tile.shape
    out = cx.temp(cols, rows)
    for row in range(rows):
        for col in range(cols):
            cx.issue('copy', out.rows(col, 1).cols(row), tile.rows(row, 1).cols(col))
    return out


def _norm(cx, vector):
    """Scale extreme vectors by powers of two before squaring, as for hypot."""
    op = cx.binary
    negative_max = cx.temp(vector.shape[0], 1)
    cx.issue('min_cols', negative_max, op('neg', op('abs', vector)))
    large = op('lt', negative_max, -(2.**60))
    small = op('ge', negative_max, -(2.**-60))
    scale = cx.select(large, op('fill', large, 2.**-80), 1.)
    undo = cx.select(large, op('fill', large, 2.**80), 1.)
    cx.issue('copy_if', scale, op('fill', small, 2.**90), small)
    cx.issue('copy_if', undo, op('fill', small, 2.**-90), small)
    unit, length = emit_normalize3(cx, _math._scale(cx, scale, vector))
    cx.release(unit)
    return op('mul', length, undo)


def _motion(cx, frame, inverse, local_pos, local_quat, relative):
    op = cx.binary
    before, current = frame.cols(6, 4), frame.cols(10, 4)
    delta = _math.emit_quat_mul(cx, current, _math.emit_quat_inv(cx, before))
    flip = op('lt', delta.cols(0), 0.)
    short = cx.select(_repeat(cx, flip, 4), op('neg', delta), delta)
    axis, sine = emit_normalize3(cx, short.cols(1, 3))
    angle = op('scale', emit_atan2(cx, sine, short.cols(0)), 2.)
    omega = _math._scale(cx, op('mul', angle, inverse), axis)
    origin = frame.cols(3, 3)
    velocity = _math._scale(cx, inverse, op('sub', origin, frame.cols(0, 3)))
    arm = _math.emit_rotate(cx, local_pos, current)
    linear = op('add', velocity, _math.emit_cross(cx, omega, arm))
    linear = op('add', linear, _math.emit_rotate(cx, relative.cols(0, 3), current))
    angular = op('add', omega, _math.emit_rotate(cx, relative.cols(3, 3), current))
    change = op('sub', _math._join(cx, velocity, omega), frame.cols(14, 6))
    return (op('add', origin, arm), _math.emit_quat_mul(cx, current, local_quat),
            _math._join(cx, linear, angular), _math._scale(cx, inverse, change))


def emit(cx, model, constants=()):
    """Borrow input fields; replace the state bindings with newly allocated outputs."""
    bodies, supports = model.nbody, model.nsupport
    original = set(range(len(cx.shapes))) - cx.free
    op = cx.binary
    fields = dict(cx.fields)
    for name in sorted(_INT.intersection(BINDING.reads)):
        fields[name] = op('copy', fields[name])

    def any_col(tile):
        total = cx.temp(tile.shape[0], 1)
        cx.issue('sum_cols', total, tile)
        return op('ge', total, 1.)

    def by_body(mask):
        return any_col(_transpose(cx, op('mul', chosen, _repeat(cx, mask, bodies))))

    def in_island(mask, per_body):
        return any_col(op('mul_rows', mask, _transpose(cx, per_body)))

    def broadcast(value):
        return _conv.gather_static(cx, value, [0] * bodies)

    chosen = op('mul', fields['members'], _repeat(cx, fields['selected'], bodies))
    sleeping = fields['sleeping']
    frozen = op('mul_rows', chosen, _transpose(cx, sleeping))
    has_sleep = any_col(frozen)
    ids = fields['support']
    valid = op('mul', op('ge', ids, 0.), op('lt', ids, supports))
    missing = in_island(frozen, op('le', valid, 0.))
    different = op('ge', op('abs', op('sub', ids, fields['previous_support'])), 1.)
    switched = in_island(frozen, op('mul', valid, different))
    count = op('fill', has_sleep, 0.)
    table = _math._join(cx, fields['xpos'], fields['xquat'], fields['previous_qvel'])
    frame = cx.temp(bodies, 20)
    cx.issue('fill', frame, frame, 0.)
    for index in range(supports):
        match = op('le', op('abs', op('offset', ids, -index)), 0.)
        cx.issue('add', count, count, in_island(frozen, match))
        mask = _repeat(cx, match, 20)
        source = broadcast(table.rows(index, 1))
        cx.issue('copy_if', frame, source, mask)
        cx.release(mask)
        cx.release(source)
    reason = op('add', op('scale', switched, 4.), op('scale', missing, 8.))
    cx.issue('add', reason, reason, op('scale', op('ge', count, 2.), 16.))
    recover = op('mul', sleeping, by_body(op('le', reason, 0.)))
    inverse = broadcast(emit_recip(cx, fields['dt'], seed=lambda ctx, step: ctx.binary('recip_exact', step), steps=0))
    relative = fields['local_qvel']
    position, quat, twist, change = _motion(cx, frame, inverse, fields['local_pos'], fields['local_quat'], relative)
    for name, value in zip(_STATE[:3], (position, quat, twist), strict=True):
        cx.fields[name] = cx.select(_repeat(cx, recover, value.shape[1]), value, fields[name])

    for name, vector, limits, bit in (('activity', relative, _PARAMS[1:3], 1.),
                                      ('acceleration', change, _PARAMS[3:], 2.)):
        norms = _math._join(cx, *(_norm(cx, vector.cols(start, 3)) for start in (0, 3)))
        result = cx.select(_repeat(cx, recover, 2), norms, 0.)
        cx.fields[name] = result
        threshold = broadcast(_math._join(cx, *(fields[key] for key in limits)))
        exceeded = any_col(op('greater', result, threshold))
        cx.issue('add', reason, reason, op('scale', in_island(chosen, exceeded), bit))
    force = op('greater', op('abs', fields['xfrc_applied']), op('fill', fields['xfrc_applied'], 0.))
    for flag, bit in ((any_col(force), 32.), (op('le', sleeping, 0.), 64.)):
        event = op('mul', has_sleep, in_island(chosen, flag))
        cx.issue('add', reason, reason, op('scale', event, bit))
    wake = by_body(op('ge', reason, 1.))
    keep = op('le', wake, 0.)
    cx.fields['qacc_warmstart'] = cx.select(_repeat(cx, keep, 6), fields['qacc_warmstart'], 0.)
    for name, value in (('reason', reason), ('wake', wake), ('sleeping', op('mul', sleeping, keep)),
                        ('first_awake', op('mul', sleeping, wake))):
        out = cx.temp(*value.shape, dtype=nl.int32)
        cx.issue('copy', out, value)
        cx.fields[name] = out
    retained = original | {tile.slot for tile in cx.fields.values()}
    for slot in sorted(set(range(len(cx.shapes))) - retained - cx.free):
        cx.release(_conv.Tile(slot, 0, cx.shapes[slot][2], 0, cx.shapes[slot][3]))


def build(m, G=1):
    bodies, islands, supports = m.nbody, m.nisland, max(1, m.nsupport)
    cx = _conv.Context(G)
    tails = ((bodies, 3), (bodies, 4), (bodies, 6), (bodies, 6), (bodies, 1),
             (islands, bodies), (islands, 1), (bodies, 1), (bodies, 1), (supports, 6), (supports, 8),
             (supports, 6), (bodies, 3), (bodies, 4), (bodies, 6), (bodies, 6), *((1, 1),) * 5)
    for name, tail in zip(BINDING.reads, tails, strict=True):
        cx.fields[name] = cx.temp(*tail, dtype=nl.int32 if name in _INT else nl.float32)
    emit(cx, m)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(tails) + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition')

    @nki.jit
    def kernel(world_pos, world_quat, qvel, warm, sleeping, members, selected, previous_support, support,
               xpos, xquat, previous_qvel, local_pos, local_quat, local_qvel, force, dt, linear, angular, accel, spin):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((world_pos, world_quat, qvel, warm, sleeping, members, selected,
                                       previous_support, support, xpos, xquat, previous_qvel, local_pos, local_quat,
                                       local_qvel, force, dt, linear, angular, accel, spin)):
            nisa.dma_copy(dst=slots[index], src=field)
        _conv.execute_ops(slots, ops)
        results = []
        for slot in outputs:
            out = nl.ndarray(shapes[slot], dtype=dtypes[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[slot])
            results.append(out)
        return tuple(results)

    inputs = tuple(np.int32 if name in _INT else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                        cx.slot_bytes, kernel, shapes[:len(tails)], inputs)


def run(state, members, selected, previous_support, support, xpos, xquat, previous_qvel,
        local_pos, local_quat, local_qvel, xfrc_applied, dt, *, linear_limit, angular_limit,
        acceleration_limit, angular_acceleration_limit, launch=None, G=1):
    """Batch the explicit array interface; launch defaults to the NKI simulator."""
    nenv, islands, bodies = members.shape
    supports = xpos.shape[1]
    if state.xpos.dtype != np.float32:
        raise TypeError('moving-frame kernel requires float32 state')
    for ids in (previous_support, support):
        if ids.dtype.kind != 'i' or ids.shape != (nenv, bodies):
            raise ValueError('expected signed support IDs per body')
        if ids.size and (ids.min() < -(2**31) or ids.max() >= 2**31):
            raise ValueError('support IDs must fit the int32 ports')
    kernel = build(Dimensions(bodies, islands, supports), G)
    ports = SimpleNamespace(nenv=nenv, **dict(zip(_STATE, state, strict=True)), members=members, selected=selected,
                            previous_support=previous_support, support=support, xpos=xpos, xquat=xquat,
                            previous_qvel=previous_qvel, local_pos=local_pos, local_quat=local_quat,
                            local_qvel=local_qvel, xfrc_applied=xfrc_applied)
    if not supports:
        for name, width in (('xpos', 6), ('xquat', 8), ('previous_qvel', 6)):
            setattr(ports, name, np.zeros((nenv, 1, width), np.float32))
    params = (dt, linear_limit, angular_limit, acceleration_limit, angular_acceleration_limit)
    for name, value in zip(_PARAMS, params, strict=True):
        setattr(ports, name, np.broadcast_to(value, (nenv,)))
    batches = [kernel.simulate_batch(*args) if launch is None else launch(kernel, *args)
               for args in kernel.batches(ports)]
    templates = (*state, np.empty((nenv, bodies, 2), np.float32), np.empty((nenv, bodies, 2), np.float32),
                 np.empty(selected.shape, np.uint8), state.sleeping, state.sleeping)
    result = []
    for index, template in enumerate(templates):
        if not batches:
            result.append(np.empty_like(template))
        else:
            rows = np.concatenate([batch[index] for batch in batches]).reshape(-1, *template.shape[1:])
            result.append(rows[:nenv].astype(template.dtype, copy=False))
    return MovingFrame(type(state)(*result[:5]), *result[5:])
