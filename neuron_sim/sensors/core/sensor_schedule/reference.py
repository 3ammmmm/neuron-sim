"""One observation commit from the completed physical sensor bank."""

import numpy as np

from neuron_sim.sensors.core.sensor_schedule.static import BASE, KEY, LIMBS
from neuron_sim.sensors.core.sensor_schedule.static import BINDING as BINDING
from neuron_sim.sensors.observation.observation_schedule.reference import ScheduleResult, observation_schedule


def stamps(digits):
    return np.where(digits[..., 0] < 0, -1, digits @ (BASE ** np.arange(LIMBS, dtype=np.int64)))


def _digits(values):
    digits = (values[..., None] >> (11 * np.arange(LIMBS))) & (BASE - 1)
    digits[values < 0] = -1
    return digits.astype(np.int32)


def run(model, data):
    specs = model.stat[KEY]
    now = stamps(data.sensor_clock)
    sample = data.sensor_wait <= 0
    period, stride, delay = np.array([(spec.period, spec.stride, spec.delay) for spec in specs], np.int32).T
    wait = data.sensor_wait + sample * period - stride
    raw = np.zeros_like(data.sensor_queue[:, :, 0])
    held = np.zeros_like(raw)
    for index, spec in enumerate(specs):
        block = slice(spec.address, spec.address + spec.width)
        raw[:, index, :spec.width] = data.sensor_raw[:, block]
        held[:, index, :spec.width] = data.sensor_held[:, block]
    source = stamps(data.sensor_source_step)
    prior = ScheduleResult(data.sensor_queue, stamps(data.sensor_queued_step), held, source, source >= 0)
    phase = (now[:, None] & 1) ^ ~sample
    result = observation_schedule(raw, now, 2, phase, delay, prior)
    published = np.empty_like(data.sensor_held)
    for index, spec in enumerate(specs):
        published[:, spec.address:spec.address + spec.width] = result.observation[:, index, :spec.width]
    return data.replace(sensor_clock=_digits(now + 1), sensor_wait=wait, sensor_queue=result.queue,
                        sensor_queued_step=_digits(result.queued_step), sensor_held=published,
                        sensor_source_step=_digits(result.source_step), sensor_valid=result.valid.astype(np.int32),
                        sensor_sample=sample.astype(np.int32),
                        sensor_delivery=(result.source_step > source).astype(np.int32))
