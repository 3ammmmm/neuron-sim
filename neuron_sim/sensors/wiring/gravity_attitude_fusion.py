"""Binds the simulation's gyro and accelerometer readings, gravity and timestep to gravity_attitude_fusion."""

import numpy as np

from neuron_sim import ops
from neuron_sim.sensors.wiring import _frames
from neuron_sim.types import SensorType


def sensor_columns(sensor_type, sensor_adr, name_sensoradr, names, kind, sensor=None):
    """Return the three sensordata columns of one three-axis sensor of ``kind``.

    ``sensor`` is a sensor id, a sensor name, or None for the first sensor of that kind in the whole model.
    A name is the full model name or, in a Scene, the short name without the entity prefix when exactly one
    sensor has it (as ``sim.sensor`` takes it); a short name that several entities share is refused with
    the full names listed. In a scene with several robots, name the sensor: None may pick another robot's.
    """
    sensor_type = np.asarray(sensor_type)
    label = kind.name.lower()
    if sensor is None:
        found = np.flatnonzero(sensor_type == kind)
        if not found.size:
            raise ValueError(f'the model has no {label} sensor')
        sensor = int(found[0])
    elif isinstance(sensor, str):
        sensor = _frames.sensor_index(names, name_sensoradr, sensor)
    sensor = int(sensor)
    if not 0 <= sensor < len(sensor_type) or sensor_type[sensor] != kind:
        raise ValueError(f'sensor {sensor} is not a {label} sensor')
    start = int(sensor_adr[sensor])
    return slice(start, start + 3)


def run(sensordata, sensor_type, sensor_adr, name_sensoradr, names, opt, device, *, quat=None, bias=None,
        gyro_sensor=None, accelerometer_sensor=None, dt=None, **options):
    """Advance the caller's attitude estimate of one IMU site by its current readings.

    The gyro and specific force are the readings of ``gyro_sensor`` and ``accelerometer_sensor``
    (id, full name, or scene short name such as ``"gyro"`` for ``"drone/gyro"``; default the first gyro
    and first accelerometer in the whole model, which in a multi-robot scene may belong to another
    robot, so name them there), in the sensor frame;
    gravity is the model's. ``quat`` (E, 4) and ``bias`` (E, 3) are the previous estimate (default
    identity and zero). ``dt`` is the time since the previous call (default the model timestep,
    for one call per step). ``options`` are the keyword arguments of ``gravity_attitude_fusion``
    (``gyro_valid``, ``force_valid``, ``reset``, ``kp``, ``ki``, ``bias_limit``). Returns the
    ``GravityAttitudeResult``; nothing is written to the simulation.
    """
    table = (sensor_type, sensor_adr, name_sensoradr, names)
    gyro = np.ascontiguousarray(sensordata[:, sensor_columns(*table, SensorType.GYRO, gyro_sensor)])
    force = np.ascontiguousarray(
        sensordata[:, sensor_columns(*table, SensorType.ACCELEROMETER, accelerometer_sensor)])
    nenv, dtype = len(sensordata), sensordata.dtype
    if quat is None:
        quat = np.zeros((nenv, 4), dtype)
        quat[:, 0] = 1
    if bias is None:
        bias = np.zeros((nenv, 3), dtype)
    gravity = np.broadcast_to(np.asarray(opt.gravity, dtype), (nenv, 3)).copy()
    dt = opt.timestep if dt is None else dt
    return ops.run('gravity_attitude_fusion', quat, bias, gyro, force, gravity, dt, device=device, **options)
