"""Static scalar drive program with independent per-partition FIFO shifts."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.runtime import conv
from neuron_sim.actuation.core.actuation.kernel import _clip
from neuron_sim.actuation.core.explicit_actuator.static import BINDING, MLP, Motor, ports, sizes


def _network(cx, drive, inputs, result):
    cx.issue('fill', result, result, drive.output_bias)
    for row, bias, weight in zip(drive.weights, drive.bias, drive.output, strict=True):
        hidden = cx.binary('fill', result, bias)
        for source, coefficient in zip(inputs, row, strict=True):
            term = cx.binary('scale', source, coefficient)
            cx.issue('add', hidden, hidden, term)
            cx.release(term)
        mask = cx.binary('ge', hidden, 0.)
        positive = cx.select(mask, hidden, 0.)
        cx.issue('scale', positive, positive, weight)
        cx.issue('add', result, result, positive)
        for tile in (positive, mask, hidden):
            cx.release(tile)


def emit(cx, model):
    fields = cx.fields
    history, pending = fields['explicit_history'], fields['explicit_next']
    program = ports(model)
    if not any(port.channel.delay for port in program):
        cx.issue('copy', pending, history)
    cx.issue('copy', fields['explicit_ctrl'], fields['ctrl'])
    for port in program:
        raw = fields['ctrl'].rows(port.control, 1)
        delay = int(port.channel.delay)
        if delay:
            if delay > 1:
                cx.issue('copy', pending.rows(port.start, delay - 1), history.rows(port.start + 1, delay - 1))
            cx.issue('copy', pending.rows(port.start + delay - 1, 1), raw)
            raw = history.rows(port.start, 1)
        value = cx.binary('copy', raw)
        if port.limits:
            _clip(cx, value, port.limits)
        speed = fields['actuator_velocity'].rows(port.output, 1)
        result = fields['explicit_ctrl'].rows(port.control, 1)
        drive = port.channel.drive
        if isinstance(drive, Motor):
            back = cx.binary('scale', speed, drive.stall / drive.free_speed)
            cx.issue('scale', result, value, drive.stall)
            cx.issue('sub', result, result, back)
            cx.release(back)
            cx.issue('offset', result, result, -drive.load)
            _clip(cx, result, (-drive.limit, drive.limit))
        elif isinstance(drive, MLP):
            length = fields['actuator_length'].rows(port.output, 1)
            _network(cx, drive, (value, length, speed), result)
        else:
            cx.issue('copy', result, value)
        cx.release(value)


def build(model, G=1):
    if type(G) is not int or G < 1:
        raise ValueError('G must be a positive integer')
    return model.cache((__name__, G), lambda: _build(model, G))


def _build(model, G):
    cx = conv.Context(G)
    for name, size in zip(BINDING.reads + BINDING.writes, sizes(model), strict=True):
        cx.fields[name] = cx.temp(size, 1)
    emit(cx, model)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    inputs = tuple(shape[:3] for shape in shapes[:len(BINDING.reads)])
    destinations = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(inputs) + len(destinations)

    @nki.jit
    def explicit_kernel(control, length, velocity, history):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        arguments = (control, length, velocity, history)
        for index in range(len(inputs)):
            nisa.dma_copy(dst=slots[index], src=arguments[index].reshape(shapes[index]))
        conv.execute_ops(slots, ops)
        outputs = []
        for index in destinations:
            shape = shapes[index][:3]
            result = nl.ndarray(shape, dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index].reshape(shape))
            outputs.append(result)
        return tuple(outputs)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       explicit_kernel, inputs)
