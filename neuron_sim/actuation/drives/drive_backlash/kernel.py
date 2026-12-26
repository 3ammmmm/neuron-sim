"""Two-flank drive sampling and shared load reduction on resident tiles."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.types import Binding

BINDING = Binding('drive_backlash',
                  ('input_pos', 'output_pos', 'input_vel', 'output_vel', 'side', 'gap', 'stiffness',
                   'damping', 'forcerange', 'actuator_moment', 'reset'),
                  ('travel', 'deflection', 'side', 'actuator_force', 'input_force', 'qfrc_actuator'))


def _override(cx, dst, value, mask):
    cx.issue('copy_if', dst, value, mask)
    cx.release(mask)


def _clip(cx, dst, value, lower, upper):
    cx.issue('copy', dst, value)
    _override(cx, dst, lower, cx.binary('greater', lower, value))
    _override(cx, dst, upper, cx.binary('greater', value, upper))


def emit(cx, model, constants):
    fields = cx.fields
    gap = fields['gap']
    offset = cx.binary('sub', fields['input_pos'], fields['output_pos'])
    rate = cx.binary('sub', fields['input_vel'], fields['output_vel'])
    lower = cx.binary('neg', gap)
    _clip(cx, fields['travel'], offset, lower, gap)
    cx.issue('sub', fields['deflection'], offset, fields['travel'])

    history = cx.binary('copy', fields['side'])
    keep = cx.binary('le', fields['reset'], 0)
    cx.issue('mul_rows', history, history, keep)
    cx.release(keep)
    zero = cx.binary('fill', gap, 0.)
    one = cx.binary('fill', gap, 1.)
    negative = cx.binary('fill', gap, -1.)
    _override(cx, history, one, cx.binary('greater', rate, zero))
    _override(cx, history, negative, cx.binary('lt', rate, 0.))
    cx.release(negative)
    positive = cx.binary('greater', history, zero)
    negative = cx.binary('lt', history, 0.)
    cx.release(history)
    for match, outer, inner in ((positive, offset, gap), (negative, lower, offset)):
        _override(cx, match, zero, cx.binary('greater', inner, outer))
        _override(cx, match, one, cx.binary('greater', outer, inner))
    side = cx.binary('sub', positive, negative)
    cx.issue('copy', fields['side'], side)
    for tile in (lower, one, positive, negative, offset):
        cx.release(tile)

    effort = cx.binary('mul', fields['stiffness'], fields['deflection'])
    cx.issue('mul', rate, rate, fields['damping'])
    cx.issue('add', effort, effort, rate)
    cx.release(rate)
    push = cx.binary('mul', side, effort)
    cx.release(side)
    transmitted = cx.binary('copy', zero)
    _override(cx, transmitted, effort, cx.binary('greater', push, zero))
    _override(cx, transmitted, effort, cx.binary('le', gap, 0.))
    for tile in (zero, push, effort):
        cx.release(tile)
    force = fields['actuator_force']
    limits = fields['forcerange']
    _clip(cx, force, transmitted, limits.cols(0), limits.cols(1))
    cx.release(transmitted)
    cx.issue('neg', fields['input_force'], force)

    moment = fields['actuator_moment']
    terms = cx.temp(*moment.shape)
    for axis in range(model.nv):
        cx.issue('mul', terms.cols(axis), moment.cols(axis), force)
    load = fields['qfrc_actuator']
    cx.issue('copy', load, terms.rows(0, 1))
    for drive in range(1, model.nu):
        cx.issue('add', load, load, terms.rows(drive, 1))
    cx.release(terms)


def build(m, G=1):
    """Build for positive nu and nv; broadcast model parameters over environments on packing."""
    if min(m.nu, m.nv) < 1:
        raise ValueError('expected positive drive and load counts')
    cx = conv.Context(G)
    sizes = {'reset': (1, 1), 'forcerange': (m.nu, 2), 'actuator_moment': (m.nu, m.nv),
             'qfrc_actuator': (1, m.nv)}
    for name in dict.fromkeys(BINDING.reads + BINDING.writes):
        dtype = nl.int32 if name in ('side', 'reset') else nl.float32
        cx.fields[name] = cx.temp(*sizes.get(name, (m.nu, 1)), dtype)
    emit(cx, m, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(BINDING.reads) + len(outputs)

    @nki.jit
    def backlash(input_pos, output_pos, input_vel, output_vel, side, gap, stiffness, damping,
                 forcerange, actuator_moment, reset):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        inputs = (input_pos, output_pos, input_vel, output_vel, side, gap, stiffness, damping,
                  forcerange, actuator_moment, reset)
        for index, field in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        result = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm) for index in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=slots[slot])
        return result[0], result[1], result[2], result[3], result[4], result[5]

    types = tuple(np.int32 if name in ('side', 'reset') else np.float32 for name in BINDING.reads)
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                       cx.slot_bytes, backlash, shapes[:len(types)], types)
