"""``Options(observation_decimator=...)``: anti-aliased decimation of every sensordata channel.

It replaces the sample clock of the sensor schedule: the schedule takes every frame (so ``interval`` must
be left unset; ``delay`` still applies) and this term decides which frames deliver. Each frame every
channel goes through its second-order filter; one filtered value every ``period`` frames is delivered and
held until the next delivery.

Parameters, each a scalar or one value per sensordata channel: ``coeff`` (``[C, 5]`` or five values
``b0, b1, b2, a1, a2`` with ``a0 = 1``), ``period`` (integer frames, at least one) and optionally
``emit_phase`` (integer, ``0 <= emit_phase < period``; default 0, so the first frame delivers). State:
``sensor_decimator_history`` (``x[-1], x[-2], y[-1], y[-2]`` per channel), ``sensor_decimator_phase``,
``sensor_decimator_valid`` (true on the frames that deliver) and ``sensor_clock_held`` (the held values,
zero before the first delivery).
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.sensors.wiring import _frames

NAME = 'observation_decimator'
REQUIRED = ('coeff', 'period')
INPUTS = ()


def check(model, parameters):
    parameters = _frames.mapping(NAME, parameters, REQUIRED, ('emit_phase',))
    count = model.nsensordata
    values = {'coeff': _frames.per_channel(NAME, 'coeff', parameters['coeff'], count, (5,)),
              'period': _frames.per_channel(NAME, 'period', parameters['period'], count, dtype=np.int64),
              'emit_phase': _frames.per_channel(NAME, 'emit_phase', parameters.get('emit_phase', 0), count,
                                                dtype=np.int64)}
    zero = np.zeros((1, count), model.dtype)
    _frames.checked(NAME, lambda: ops.reference(NAME)(zero, values['coeff'], values['period'],
                                                      np.ones(zero.shape, np.bool_),
                                                      emit_phase=values['emit_phase']))
    return _frames.frozen(values)


def fields(model, parameters):
    frame = (model.nsensordata,)
    return {'sensor_decimator_history': ((*frame, 4), 'real', 0), 'sensor_decimator_phase': (frame, 'int', 0),
            'sensor_decimator_valid': (frame, 'bool', 0), 'sensor_clock_held': (frame, 'real', 0)}


def advance(model, data, raw, parameters):
    result = ops.run(NAME, raw, parameters['coeff'].astype(raw.dtype), parameters['period'],
                     np.ones(raw.shape, np.bool_), data.sensor_decimator_history, data.sensor_decimator_phase,
                     emit_phase=parameters['emit_phase'], device='reference')
    held = np.where(result.valid, result.value, data.sensor_clock_held)
    return held, {'sensor_decimator_history': result.history, 'sensor_decimator_phase': result.phase,
                  'sensor_decimator_valid': result.valid, 'sensor_clock_held': held}
