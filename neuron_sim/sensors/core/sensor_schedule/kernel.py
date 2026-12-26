"""Device-side rational clocks, ragged sensor packing and observation commit."""

from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.sensors.observation.observation_schedule import kernel as observation_schedule
from neuron_sim.runtime.conv import CAPACITY, CapacityError, Context, Kernel, execute_ops
from neuron_sim.sensors.core.sensor_schedule.static import BASE, BINDING, KEY, LIMBS, fields


def emit(cx, specs, raw, clock, wait, queue, queued, held, source):
    count = len(specs)
    width = max(spec.width for spec in specs)
    frame, previous = (cx.temp(count, width) for _ in range(2))
    for tile in (frame, previous):
        cx.issue('fill', tile, tile, 0.)
    steps = cx.temp(count, LIMBS, nl.int32)
    lag = cx.temp(count, 1)
    remaining = cx.binary('copy', wait)
    skip = cx.binary('ge', remaining, 1.)
    parity = cx.temp(1, 1, nl.int32)
    cx.issue('mask_bits', parity, clock.cols(0), 1)
    phase = cx.temp(count, 1)
    for index, spec in enumerate(specs):
        for padded, flat in ((frame, raw), (previous, held)):
            cx.issue('copy', padded.rows(index, 1).cols(0, spec.width), flat.cols(spec.address, spec.width))
        cx.issue('copy', steps.rows(index, 1), clock)
        cx.issue('fill', lag.rows(index, 1), lag.rows(index, 1), spec.delay)
        cx.issue('copy', phase.rows(index, 1), parity)
        row = remaining.rows(index, 1)
        sampled = cx.binary('offset', row, spec.period - spec.stride)
        cx.issue('offset', row, row, -spec.stride)
        cx.issue('copy_if', sampled, row, skip.rows(index, 1))
        cx.issue('copy', wait.rows(index, 1), sampled)
        cx.release(sampled)
    cx.issue('sub', phase, phase, skip)
    cx.issue('mul', phase, phase)
    period, active, reset = (cx.binary('fill', lag, value) for value in (2., 1., 0.))
    outputs = observation_schedule.emit(cx, frame, steps, period, phase, lag, active, reset,
                                        queue, queued, previous, source)
    for index, spec in enumerate(specs):
        cx.issue('copy', held.cols(spec.address, spec.width), previous.rows(index, 1).cols(0, spec.width))
    carry = cx.binary('fill', parity, 1.)
    for index in range(LIMBS):
        digit = cx.binary('copy', clock.cols(index))
        cx.issue('add', digit, digit, carry)
        cx.issue('ge', carry, digit, BASE)
        correction = cx.binary('scale', carry, -BASE)
        cx.issue('add', digit, digit, correction)
        cx.issue('copy', clock.cols(index), digit)
        cx.release(digit)
        cx.release(correction)
    return clock, wait, queue, queued, held, source, *outputs[4:7]


def build(model, G=1):
    specs = model.stat[KEY]
    layout = fields(model)
    cx = Context(G)
    inputs = []
    types = []
    for name in BINDING.reads:
        shape, kind, _ = layout[name]
        rows = 1 if name in ('sensor_raw', 'sensor_clock', 'sensor_held') else len(specs)
        inputs.append(cx.temp(rows, prod(shape) // rows, nl.float32 if kind == 'real' else nl.int32))
        types.append(np.float32 if kind == 'real' else np.int32)
    indices = tuple(tile.slot for tile in emit(cx, specs, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    if cx.slot_bytes > CAPACITY:
        raise CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {CAPACITY}')
    cx.instructions['DMA'] = len(inputs) + len(indices)

    @nki.jit
    def kernel(sensor_raw, sensor_clock, sensor_wait, sensor_queue, sensor_queued_step, sensor_held,
               sensor_source_step):
        ports = sensor_raw, sensor_clock, sensor_wait, sensor_queue, sensor_queued_step, sensor_held, sensor_source_step
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        for idx in range(len(ports)):
            nisa.dma_copy(dst=slots[idx], src=ports[idx])
        execute_ops(slots, ops)
        results = []
        for idx in indices:
            output = nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[idx])
            results.append(output)
        return tuple(results)

    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                  kernel, shapes[:len(inputs)], tuple(types))
