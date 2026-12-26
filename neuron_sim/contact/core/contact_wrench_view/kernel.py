"""Directed contact loads from committed slots, without a solver launch."""

from itertools import groupby

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.types import Binding, Model, Option, make_data_class

BINDING = Binding('contact_wrench_view',
                  ('local_force', 'contact_frame', 'contact_pos', 'contact_geom', 'valid',
                   'body_pairs', 'reference', 'dt', 'geom_pairs'),
                  ('force', 'torque', 'linear_impulse', 'angular_impulse', 'count'))
_Data = make_data_class(BINDING.reads + BINDING.writes)
_INTEGER = ('contact_geom', 'valid', 'body_pairs', 'geom_pairs', 'count')


def bind(local_force, contact_frame, contact_pos, contact_geom, geom_bodyid, valid,
         body_pairs, reference, dt, *, geom_pairs=None):
    """Pack the array API into a private model and launchable Data."""
    envs, slots, _ = local_force.shape
    queries = body_pairs.shape[1]
    if geom_pairs is None:
        geom_pairs = np.full(body_pairs.shape, -1, np.int32)
    duration = np.broadcast_to(np.asarray(dt, np.float32), (envs,))
    inputs = (local_force, contact_frame, contact_pos, contact_geom, valid, body_pairs, reference, duration, geom_pairs)
    shapes = ((slots, 6), (slots, 3, 3), (slots, 3), (slots, 2), (slots,), (queries, 2),
              (queries, 3), (), (queries, 2))
    for name, array, shape in zip(BINDING.reads, inputs, shapes, strict=True):
        if array.shape != (envs, *shape):
            raise ValueError(f'wrong shape for {name}')
        if name not in _INTEGER and array.dtype != np.float32:
            raise TypeError(f'{name} must be float32')
    if not slots:
        inputs = tuple(np.zeros((envs, 1, *array.shape[2:]), array.dtype) for array in inputs[:5]) + inputs[5:]
    sizes = dict(nslot=max(1, slots), nquery=queries)
    model = Model(Option(), sizes, dict(geom_bodyid=np.asarray(geom_bodyid)), {}, np.float32)
    outputs = [np.zeros((envs, queries, 3), np.float32) for _ in range(4)]
    return model, _Data(envs, np.float32, *inputs, *outputs, np.zeros((envs, queries), np.int32))


def _bodies(cx, model, geom):
    bodies = cx.binary('fill', geom, -1.)
    start = 0
    for body, members in groupby(model.geom_bodyid):
        stop = start + sum(1 for _ in members)
        mask = cx.binary('ge', geom, start)
        below = cx.binary('lt', geom, stop)
        cx.issue('mul', mask, mask, below)
        value = cx.binary('fill', geom, float(body))
        cx.issue('copy_if', bodies, value, mask)
        _math._release(cx, mask, below, value)
        start = stop
    return bodies


def _equal(cx, left, right):
    delta = cx.binary('sub', left, right)
    cx.issue('abs', delta, delta)
    cx.issue('lt', delta, delta, .5)
    return delta


def _direction(cx, bodies, geom, active, pair, filters, reverse):
    match = cx.binary('copy', active)
    for endpoint in range(2):
        side = endpoint ^ reverse
        same = _equal(cx, bodies.cols(side), pair.cols(endpoint))
        cx.issue('mul', match, match, same)
        requested = filters.cols(endpoint)
        selected = _equal(cx, geom.cols(side), requested)
        wildcard = cx.binary('offset', requested, 1.)
        cx.issue('abs', wildcard, wildcard)
        cx.issue('lt', wildcard, wildcard, .5)
        cx.issue('add', selected, selected, wildcard)
        cx.issue('mul', match, match, selected)
        _math._release(cx, same, selected, wildcard)
    return match


def _sum(cx, target, terms):
    cx.issue('copy', target, terms.rows(0, 1))
    for slot in range(1, terms.shape[0]):
        cx.issue('add', target, target, terms.rows(slot, 1))


def emit(cx, model):
    """Borrow all fields; rotate once per slot and reuse across directed queries."""
    fields = cx.fields
    geom, frame, local = fields['contact_geom'], fields['contact_frame'], fields['local_force']
    bodies = _bodies(cx, model, geom)
    active = _equal(cx, bodies.cols(0), bodies.cols(1))
    cx.issue('lt', active, active, .5)
    cx.issue('mul', active, active, fields['valid'])
    for side in range(2):
        present = cx.binary('ge', geom.cols(side), 0)
        cx.issue('mul', active, active, present)
        cx.release(present)
    force = _math.emit_mat_t_vec(cx, frame, local.cols(0, 3))
    torque = _math.emit_mat_t_vec(cx, frame, local.cols(3, 3))
    ones = cx.binary('fill', force, 1.)
    for query in range(model.nquery):
        pair = cx.binary('mul_rows', ones.cols(0, 2), fields['body_pairs'].rows(query, 1))
        filters = cx.binary('mul_rows', ones.cols(0, 2), fields['geom_pairs'].rows(query, 1))
        forward, reverse = (_direction(cx, bodies, geom, active, pair, filters, order) for order in (0, 1))
        _math._release(cx, pair, filters)
        sign = cx.binary('sub', forward, reverse)
        mask = cx.binary('add', forward, reverse)
        _math._release(cx, forward, reverse)
        count = cx.temp(1, 1)
        _sum(cx, count, mask)
        cx.issue('copy', fields['count'].rows(query, 1), count)
        cx.release(count)
        lever = cx.binary('mul_rows', ones, fields['reference'].rows(query, 1))
        cx.issue('sub', lever, fields['contact_pos'], lever)
        moment = _math.emit_cross(cx, lever, force)
        cx.release(lever)
        cx.issue('add', moment, torque, moment)
        for name, vector in (('force', force), ('torque', moment)):
            terms = _math._scale(cx, sign, vector)
            selected = cx.binary('fill', terms, 0.)
            for axis in range(3):
                cx.issue('copy_if', selected.cols(axis), terms.cols(axis), mask)
            _sum(cx, fields[name].rows(query, 1), selected)
            _math._release(cx, selected, terms)
        _math._release(cx, moment, sign, mask)
    _math._release(cx, bodies, active, force, torque, ones)
    for load, impulse in (('force', 'linear_impulse'), ('torque', 'angular_impulse')):
        for axis in range(3):
            cx.issue('mul_rows', fields[impulse].cols(axis), fields[load].cols(axis), fields['dt'])


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))


def _build(model, group):
    slots, queries = model.nslot, model.nquery
    if not slots or not queries:
        raise ValueError('empty axes have no physical launch; use contact_wrench_view')
    if len(model.geom_bodyid) >= 2**24 or any(not 0 <= body < 2**24 for body in model.geom_bodyid):
        raise ValueError('model ids must be exactly representable by vector comparisons')
    cx = _conv.Context(group)
    sizes = ((slots, 6), (slots, 9), (slots, 3), (slots, 2), (slots, 1), (queries, 2),
             (queries, 3), (1, 1), (queries, 2), *((queries, 3),) * 4, (queries, 1))
    for name, size in zip(BINDING.reads + BINDING.writes, sizes, strict=True):
        cx.fields[name] = cx.temp(*size, nl.int32 if name in _INTEGER else nl.float32)
    cx.instructions['DMA'] = len(sizes)
    emit(cx, model)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    ninputs = len(BINDING.reads)
    nfields = len(sizes)

    @nki.jit
    def kernel(local_force, contact_frame, contact_pos, contact_geom, valid, body_pairs, reference, dt, geom_pairs):
        inputs = (local_force, contact_frame, contact_pos, contact_geom, valid, body_pairs, reference, dt, geom_pairs)
        tiles = [nl.ndarray(shapes[index], types[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(ninputs):
            nisa.dma_copy(dst=tiles[index], src=inputs[index])
        _conv.execute_ops(tiles, ops)
        outputs = []
        for index in range(ninputs, nfields):
            out = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=tiles[index])
            outputs.append(out)
        return tuple(outputs)

    dtypes = tuple(np.int32 if name in _INTEGER else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions,
                        cx.slot_bytes, kernel, shapes[:ninputs], dtypes)


def contact_wrench_view(*args, **kwargs):
    model, data = bind(*args, **kwargs)
    if model.nquery:
        data = build(model).simulate(data)
    return {name: getattr(data, name) for name in BINDING.writes}
