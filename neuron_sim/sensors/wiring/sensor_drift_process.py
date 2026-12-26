"""``Options(sensor_drift_process=...)``: Ornstein-Uhlenbeck drift added to the raw sensordata frame.

Parameters, each a scalar or one value per sensordata channel: ``correlation_time`` (seconds) and
``stationary_variance``. Each step advances the drift by the model's timestep and publishes every finite
reading plus its drift; a nonfinite reading keeps the last published value. State: ``sensor_drift`` and
``sensor_drift_published``. The caller writes the standard-normal ``sensor_drift_sample`` before a step;
the step only reads it.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.sensors.wiring import _frames

NAME = 'sensor_drift_process'
REQUIRED = ('correlation_time', 'stationary_variance')
INPUTS = ('sensor_drift_sample',)


def check(model, parameters):
    parameters = _frames.mapping(NAME, parameters, REQUIRED)
    count = model.nsensordata
    values = {name: _frames.per_channel(NAME, name, parameters[name], count) for name in REQUIRED}
    zero = np.zeros((1, count), model.dtype)
    flags = np.zeros((1, count), np.bool_)
    _frames.checked(NAME, lambda: ops.reference(NAME)(zero, zero, zero, values['correlation_time'],
                                                      values['stationary_variance'], model.opt.timestep, zero,
                                                      flags, flags, flags, np.zeros(1, np.bool_)))
    return _frames.frozen(values)


def fields(model, parameters):
    frame = (model.nsensordata,)
    return {'sensor_drift': (frame, 'real', 0), 'sensor_drift_published': (frame, 'real', 0),
            'sensor_drift_sample': (frame, 'real', 0)}


def advance(model, data, raw, parameters):
    clear = np.zeros(raw.shape, np.bool_)
    drift, published = ops.run(NAME, raw, data.sensor_drift, data.sensor_drift_published,
                               parameters['correlation_time'], parameters['stationary_variance'],
                               model.opt.timestep, data.sensor_drift_sample, np.ones(raw.shape, np.bool_),
                               clear, clear, np.zeros(data.nenv, np.bool_), device='reference')
    return published, {'sensor_drift': drift, 'sensor_drift_published': published}
