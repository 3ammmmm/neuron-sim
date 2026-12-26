# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_sensor.c (MuJoCo 4.1.0).
# Changes: fused resident mj_sensorAcc writers.
"""Acceleration-stage scalar, frame and unreduced CONTACT force writeback."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.sensors.contact import contact_unreduced_force
from neuron_sim.sensors.core.sensor_acc_frame import kernel as sensor_acc_frame
from neuron_sim.sensors.core.sensor_acc_scalar import kernel as sensor_acc_scalar
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="sensor_acc_mixed_writeback",
    summary="Acceleration-stage scalar, frame and unreduced contact force writeback in one kernel.",
    reference=(),
    kernel=("build", "BINDING", "emit", "sbuf_bytes"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)

_SOURCES = (contact_unreduced_force, sensor_acc_scalar, sensor_acc_frame)
BINDING = Binding('sensor_acc_mixed_writeback',
                  tuple(dict.fromkeys(name for source in _SOURCES for name in source.BINDING.reads)),
                  ('sensordata',))


def emit(cx, model):
    sensor_acc_scalar.emit(cx, model, {})
    sensor_acc_frame.emit(cx, model, {})
    contact_unreduced_force.emit(cx, model)


def _build(model, group):
    cx = _conv.Context(group)
    for source in _SOURCES:
        plan = source.build(model, group)
        for name, shape, dtype in zip(plan.input_names, plan.shapes, plan.dtypes, strict=True):
            if name not in cx.fields:
                cx.fields[name] = cx.temp(*shape[2:], nl.int32 if dtype == np.int32 else nl.float32)
        if not model.nsensordata:
            break
    names = tuple(cx.fields)
    emit(cx, model)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    output = cx.fields['sensordata' if model.nsensordata else 'time'].slot

    @nki.jit
    def kernel(data, field1=None, field2=None, field3=None, field4=None, field5=None, field6=None,
               field7=None, field8=None, field9=None, field10=None, field11=None, field12=None,
               field13=None, field14=None, field15=None, field16=None, field17=None):
        inputs = (data, field1, field2, field3, field4, field5, field6, field7, field8, field9,
                  field10, field11, field12, field13, field14, field15, field16, field17)
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(len(names)):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        contact_unreduced_force.execute_ops(slots, ops)
        result = nl.ndarray(shapes[output], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=result, src=slots[output])
        return result

    cx.instructions['DMA'] += len(names) + 1
    types = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in dtypes[:len(names)])
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                        kernel, shapes[:len(names)], types, input_names=names, output_names=(names[output],))


def build(m, G=1):
    if type(G) is not int or G < 1:
        raise ValueError('G must be a positive integer')
    return m.cache((__name__, G), lambda: _build(m, G))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
