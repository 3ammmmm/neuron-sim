"""Implicit thermal step for drives attached to runtime-selected sinks."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding

BINDING = Binding(
    'drive_shared_cooling',
    ('winding_temperature', 'sink_temperature', 'current', 'dt', 'group', 'resistance', 'winding_capacity',
     'contact_resistance', 'sink_capacity', 'conductance', 'ambient', 'force_limit', 'winding_onset',
     'winding_cutoff', 'sink_onset', 'sink_cutoff'),
    ('winding_temperature', 'sink_temperature', 'loss_power', 'ambient_heat', 'available_force'),
)
_SINK = {'sink_temperature', 'sink_capacity', 'conductance', 'ambient', 'sink_onset', 'sink_cutoff'}


def _scale(cx, temperature, onset, cutoff):
    span = cx.binary('sub', cutoff, onset)
    inverse = emit_recip(cx, span)
    cx.release(span)
    scale = cx.binary('sub', cutoff, temperature)
    cx.issue('mul', scale, scale, inverse)
    cx.release(inverse)
    active = cx.binary('greater', cutoff, temperature)
    positive = cx.select(active, scale, 0.)
    cx.release(active)
    cx.release(scale)
    reduced = cx.binary('greater', temperature, onset)
    result = cx.select(reduced, positive, 1.)
    cx.release(positive)
    cx.release(reduced)
    return result


def _gather(cx, masks, values):
    result = cx.binary('mul_rows', masks[0], values.rows(0, 1))
    for index, mask in enumerate(masks[1:], 1):
        term = cx.binary('mul_rows', mask, values.rows(index, 1))
        cx.issue('add', result, result, term)
        cx.release(term)
    return result


def _accumulate(cx, masks, target, terms):
    for index, mask in enumerate(masks):
        node = target.rows(index, 1)
        selected = cx.binary('mul', mask, terms)
        for drive in range(terms.shape[0]):
            cx.issue('add', node, node, selected.rows(drive, 1))
        cx.release(selected)
    cx.release(terms)


def emit(cx, fields):
    """Return five new resident tiles, preserving all input tiles."""
    winding = fields['winding_temperature']
    sink = fields['sink_temperature']
    group = fields['group']
    step = fields['dt']
    capacity = fields['winding_capacity']
    masks = []
    for index in range(sink.shape[0]):
        mask = cx.binary('ge', group, index)
        below = cx.binary('lt', group, index + 1)
        cx.issue('mul', mask, mask, below)
        cx.release(below)
        masks.append(mask)

    loss = cx.binary('mul', fields['current'], fields['current'])
    cx.issue('mul', loss, loss, fields['resistance'])
    heat = cx.binary('mul_rows', loss, step)
    contact = emit_recip(cx, fields['contact_resistance'])
    cx.issue('mul_rows', contact, contact, step)
    diagonal = cx.binary('add', capacity, contact)
    inverse = emit_recip(cx, diagonal)
    cx.release(diagonal)
    fraction = cx.binary('mul', contact, inverse)
    cooling = cx.binary('mul_rows', fields['conductance'], step)
    effective = cx.binary('add', fields['sink_capacity'], cooling)
    rhs = cx.binary('sub', fields['ambient'], sink)
    cx.issue('mul', rhs, rhs, cooling)
    _accumulate(cx, masks, effective, cx.binary('mul', fraction, capacity))
    transfer = _gather(cx, masks, sink)
    cx.issue('sub', transfer, winding, transfer)
    cx.issue('mul', transfer, transfer, capacity)
    cx.issue('add', transfer, transfer, heat)
    cx.issue('mul', transfer, transfer, fraction)
    cx.release(fraction)
    _accumulate(cx, masks, rhs, transfer)

    sink_inverse = emit_recip(cx, effective)
    cx.release(effective)
    cx.issue('mul', rhs, rhs, sink_inverse)
    cx.release(sink_inverse)
    updated_sink = cx.binary('add', sink, rhs)
    cx.release(rhs)
    exchange = cx.binary('sub', updated_sink, fields['ambient'])
    cx.issue('mul', exchange, exchange, cooling)
    cx.release(cooling)
    change = _gather(cx, masks, updated_sink)
    cx.issue('sub', change, change, winding)
    cx.issue('mul', change, change, contact)
    cx.release(contact)
    cx.issue('add', change, heat, change)
    cx.release(heat)
    cx.issue('mul', change, change, inverse)
    cx.release(inverse)
    updated_winding = cx.binary('add', winding, change)
    cx.release(change)

    sink_scale = _scale(cx, updated_sink, fields['sink_onset'], fields['sink_cutoff'])
    available = _gather(cx, masks, sink_scale)
    cx.release(sink_scale)
    for mask in masks:
        cx.release(mask)
    drive_scale = _scale(cx, updated_winding, fields['winding_onset'], fields['winding_cutoff'])
    tighter = cx.binary('greater', available, drive_scale)
    cx.issue('copy_if', available, drive_scale, tighter)
    cx.release(tighter)
    cx.release(drive_scale)
    cx.issue('mul', available, available, fields['force_limit'])
    return updated_winding, updated_sink, loss, exchange, available


def build(m=None, G=1, *, nu=None, ngroup=None):
    """Specialize only on array sizes; group indices are int32 inputs."""
    if m is not None:
        drives = m.nu if nu is None else nu
        groups = m.ngroup if ngroup is None else ngroup
        return m.cache((__name__, G, drives, groups), lambda: build(G=G, nu=drives, ngroup=groups))
    if type(nu) is not int or type(ngroup) is not int or min(nu, ngroup) < 1:
        raise ValueError('expected positive nu and ngroup')
    cx = _conv.Context(G)
    for name in BINDING.reads:
        rows = 1 if name == 'dt' else ngroup if name in _SINK else nu
        cx.fields[name] = cx.temp(rows, 1, nl.int32 if name == 'group' else nl.float32)
    outputs = tuple(tile.slot for tile in emit(cx, cx.fields))
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    count = len(BINDING.reads)
    cx.instructions['DMA'] += count + len(outputs)

    @nki.jit
    def kernel(winding, sink, current, dt, group, resistance, winding_capacity, contact_resistance,
               sink_capacity, conductance, ambient, force_limit, winding_onset, winding_cutoff,
               sink_onset, sink_cutoff):
        inputs = (winding, sink, current, dt, group, resistance, winding_capacity, contact_resistance,
                  sink_capacity, conductance, ambient, force_limit, winding_onset, winding_cutoff,
                  sink_onset, sink_cutoff)
        slots = [nl.ndarray(shapes[index], dtype=types[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(count):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        _conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    dtypes = tuple(np.int32 if name == 'group' else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:count], dtypes)
