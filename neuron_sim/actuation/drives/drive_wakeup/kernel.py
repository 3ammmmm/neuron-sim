"""Drive history and dense current-component wake propagation."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding, make_data_class


class DriveWakeup(NamedTuple):
    reference: np.ndarray
    changed: np.ndarray
    source: np.ndarray
    body_island: np.ndarray
    island_source: np.ndarray
    wake: np.ndarray
    resumed: np.ndarray
    active: np.ndarray
    asleep: np.ndarray
    quiet_time: np.ndarray


BINDING = Binding('drive_wakeup', ('ctrl', 'reference', 'enabled', 'transmission', 'body_island',
                                  'quiet_time', 'asleep', 'edges', 'valid', 'reset'), DriveWakeup._fields)
_Data = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))


class Spec(NamedTuple):
    nu: int
    nbody: int
    nedge: int


def _binary(cx, op, dst, left, right):
    cx.ops.append((op, dst.ref(), left.ref(), right.ref()))
    cx.instructions['Vector'] += 1


def _execute(slots, ops):
    for op, dest, left, right in ops:
        if op == 'drive_sum':
            nisa.tensor_reduce(dst=_conv._view(slots, dest), data=_conv._view(slots, left), op=nl.add,
                               axis=(2, 3), engine=nisa.vector_engine)
        elif op in ('eq', 'ne', 'min', 'max', 'gt', 'times'):
            func = {'eq': nl.equal, 'ne': nl.not_equal, 'min': nl.minimum, 'max': nl.maximum,
                    'gt': nl.greater, 'times': nl.multiply}[op]
            dst = _conv._view(slots, dest)
            rhs = _conv._view(slots, right)
            if rhs.shape[2] != dst.shape[2]:
                rhs = rhs.broadcast(2, dst.shape[2])
            if rhs.shape[3] != dst.shape[3]:
                rhs = rhs.broadcast(3, dst.shape[3])
            nisa.tensor_tensor(dst=dst, data1=_conv._view(slots, left), data2=rhs, op=func,
                               engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, ((op, dest, left, right),))


def _components(cx, model):
    """Union by smaller label; remove the larger slot to preserve least-body order."""
    fields = cx.fields
    ordinal = cx.temp(1, model.nbody, nl.int32)
    for body in range(model.nbody):
        column = ordinal.cols(body)
        cx.issue('fill', column, column, body)
    labels = fields['body_island']
    cx.issue('copy', labels, ordinal)
    match = cx.temp(1, model.nbody)
    left, right, low, high, merge = (cx.temp(1, 1) for _ in range(5))
    for slot in range(model.nedge):
        edge = fields['edges'].rows(slot, 1)
        for end, label in enumerate((left, right)):
            _binary(cx, 'eq', match, ordinal, edge.cols(end))
            cx.issue('mul', match, match, labels)
            cx.issue('sum_cols', label, match)
        _binary(cx, 'min', low, left, right)
        _binary(cx, 'max', high, left, right)
        cx.issue('greater', merge, high, low)
        cx.issue('mul', merge, merge, fields['valid'].rows(slot, 1))
        cx.issue('sub', low, high, low)
        cx.issue('mul', low, low, merge)
        _binary(cx, 'eq', match, labels, high)
        _binary(cx, 'times', match, match, low)
        shift = cx.temp(1, model.nbody)
        _binary(cx, 'gt', shift, labels, high)
        _binary(cx, 'times', shift, shift, merge)
        cx.issue('add', match, match, shift)
        cx.issue('sub', labels, labels, match)
        cx.release(shift)
    for tile in (ordinal, match, left, right, low, high, merge):
        cx.release(tile)


def _commands(cx, model):
    fields = cx.fields
    event = cx.temp(model.nu, 1)
    _binary(cx, 'ne', event, fields['ctrl'], fields['reference'])
    cx.issue('mul', event, event, fields['enabled'])
    keep = cx.binary('lt', fields['reset'], 1)
    cx.issue('mul_rows', event, event, keep)
    cx.release(keep)
    commit = cx.temp(model.nu, 1)
    _binary(cx, 'max', commit, fields['enabled'], fields['reset'])
    cx.issue('copy_if', fields['reference'], fields['ctrl'], commit)
    cx.release(commit)
    source = fields['source']
    zero = cx.temp(*source.shape)
    cx.issue('fill', zero, zero, 0.)
    _binary(cx, 'ne', source, fields['transmission'], zero)
    cx.release(zero)
    _binary(cx, 'times', source, source, event)
    cx.release(event)
    counts = cx.temp(model.nu, 1)
    cx.issue('sum_cols', counts, source)
    cx.issue('ge', fields['changed'], counts, 1)
    cx.release(counts)


def emit(cx, model, constants=()):
    _commands(cx, model)
    _components(cx, model)
    fields = cx.fields
    asleep, wake = fields['asleep'], fields['wake']
    awake = cx.binary('lt', asleep, 1)
    cx.issue('fill', wake, wake, 0)
    members, masked = (cx.temp(1, model.nbody) for _ in range(2))
    number, sleeping, running, pulse = (cx.temp(1, 1) for _ in range(4))
    hits = cx.temp(model.nu, model.nbody)
    counts = cx.temp(model.nu, 1)
    for island in range(model.nbody):
        cx.issue('fill', number, number, island)
        _binary(cx, 'eq', members, fields['body_island'], number)
        cx.issue('mul_rows', hits, fields['source'], members)
        cx.issue('sum_cols', counts, hits)
        cx.issue('ge', fields['island_source'].cols(island), counts, 1)
        for state, total in ((asleep, sleeping), (awake, running)):
            cx.issue('mul', masked, members, state)
            cx.issue('sum_cols', total, masked)
        cx.issue('mul', sleeping, sleeping, running)
        cx.ops.append(('drive_sum', pulse.ref(), counts.ref(), None))
        cx.instructions['Vector'] += 1
        cx.issue('add', pulse, pulse, sleeping)
        cx.issue('ge', pulse, pulse, 1)
        _binary(cx, 'times', masked, members, pulse)
        cx.issue('add', wake, wake, masked)
    for tile in (members, masked, number, sleeping, running, pulse, hits, counts, awake):
        cx.release(tile)
    cx.issue('mul', fields['resumed'], asleep, wake)
    cx.issue('sub', asleep, asleep, fields['resumed'])
    cx.issue('lt', fields['active'], asleep, 1)
    zero = cx.temp(1, model.nbody)
    cx.issue('fill', zero, zero, 0.)
    cx.issue('copy_if', fields['quiet_time'], zero, wake)
    cx.release(zero)


def build(m, G=1):
    if hasattr(m, 'cache'):
        return m.cache((__name__, G), lambda: build(Spec(m.nu, m.nbody, m.nedge), G))
    if min(m.nu, m.nbody, m.nedge) < 0:
        raise ValueError('negative capacity')
    m = Spec(max(1, m.nu), max(1, m.nbody), max(1, m.nedge))
    cx = _conv.Context(G)
    for name in dict.fromkeys(BINDING.reads + BINDING.writes):
        if name in ('ctrl', 'reference', 'enabled', 'changed'):
            shape = (m.nu, 1)
        elif name in ('transmission', 'source', 'island_source'):
            shape = (m.nu, m.nbody)
        elif name in ('edges', 'valid'):
            shape = (m.nedge, 2 if name == 'edges' else 1)
        else:
            shape = (1, 1 if name == 'reset' else m.nbody)
        real = name in ('ctrl', 'reference', 'transmission', 'quiet_time')
        cx.fields[name] = cx.temp(*shape, nl.float32 if real else nl.int32)
    emit(cx, m)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    nread = len(BINDING.reads)
    cx.instructions['DMA'] = nread + len(outputs)

    @nki.jit
    def kernel(ctrl, reference, enabled, transmission, body_island, quiet_time, asleep, edges, valid, reset):
        inputs = (ctrl, reference, enabled, transmission, body_island, quiet_time, asleep, edges, valid, reset)
        slots = [nl.ndarray(shapes[idx], dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        for idx, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[idx], src=source)
        _execute(slots, ops)
        results = []
        for idx in outputs:
            result = nl.ndarray(shapes[idx], dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[idx])
            results.append(result)
        return tuple(results)

    types = tuple(np.float32 if dtype == nl.float32 else np.int32 for dtype in dtypes[:nread])
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:nread], types)


def bind(ctrl, reference, enabled, transmission, body_island, quiet_time, asleep, edges, valid, *, reset=False):
    nenv, nu = ctrl.shape
    nbody = asleep.shape[1]
    enabled = np.broadcast_to(enabled, ctrl.shape)
    reset = np.broadcast_to(reset, (nenv,))
    shape = (nenv, nu, nbody)
    if reference.shape != ctrl.shape or any(field.dtype != np.float32 for field in (ctrl, reference, quiet_time)):
        raise ValueError('expected matching float32 controls, history and timers')
    if transmission.shape not in (shape, shape[1:]) or transmission.dtype not in (np.bool_, np.float32):
        raise ValueError('expected boolean or float32 transmission')
    if any(field.dtype != np.bool_ for field in (enabled, reset, asleep, valid)):
        raise ValueError('expected boolean masks')
    bodies = (body_island, asleep, quiet_time)
    if body_island.dtype.kind != 'i' or any(field.shape != (nenv, nbody) for field in bodies):
        raise ValueError('expected signed labels and matching body fields')
    if valid.ndim != 2 or edges.shape != (*valid.shape, 2) or edges.dtype.kind not in 'iu':
        raise ValueError('expected edge pairs and validity')
    endpoints = edges[valid]
    if (endpoints < 0).any() or (endpoints >= nbody).any():
        raise ValueError('enabled edge endpoint out of range')
    if not (np.isfinite(ctrl[enabled | reset[:, None]]).all() and np.isfinite(transmission).all()
            and np.isfinite(reference[enabled & ~reset[:, None]]).all()):
        raise ValueError('expected finite applied commands, compared references and transmission')
    if not valid.shape[1]:
        edges, valid = np.zeros((nenv, 1, 2), np.int32), np.zeros((nenv, 1), bool)
    if not nu or not nbody:
        shape = (nenv, max(1, nu), max(1, nbody))
        transmission = np.zeros(shape, bool)
        if not nu:
            ctrl = reference = np.zeros(shape[:2], np.float32)
            enabled = np.zeros(shape[:2], bool)
        if not nbody:
            body_island = np.zeros((nenv, 1), np.int32)
            asleep = np.zeros((nenv, 1), bool)
            quiet_time = np.zeros((nenv, 1), np.float32)
    return _Data(nenv, np.float32, ctrl, reference, enabled, np.broadcast_to(transmission, shape),
                 np.asarray(body_island, dtype=np.int32),
                 quiet_time, asleep, edges, valid, reset, np.empty(ctrl.shape, bool), np.empty(shape, bool),
                 np.empty(shape, bool), *(np.empty(asleep.shape, bool) for _ in range(3)))


def unbind(result, model):
    bodies = slice(None, model.nbody)
    drives = slice(None, model.nu)
    return DriveWakeup(result.reference[:, drives], result.changed[:, drives], result.source[:, drives, bodies],
                       result.body_island[:, bodies], result.island_source[:, drives, bodies], result.wake[:, bodies],
                       result.resumed[:, bodies], result.active[:, bodies], result.asleep[:, bodies],
                       result.quiet_time[:, bodies])


def run(ctrl, reference, enabled, transmission, body_island, quiet_time, asleep, edges, valid, *, reset=False, G=1):
    data = bind(ctrl, reference, enabled, transmission, body_island, quiet_time, asleep, edges, valid, reset=reset)
    model = Spec(ctrl.shape[1], asleep.shape[1], valid.shape[1])
    return unbind(build(model, G).simulate(data), model)
