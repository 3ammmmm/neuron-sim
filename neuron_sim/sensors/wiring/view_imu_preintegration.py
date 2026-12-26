"""Binds the simulation's gyro and accelerometer readings and timestep to view_imu_preintegration."""

import numpy as np

from neuron_sim import ops
from neuron_sim.sensors.wiring.gravity_attitude_fusion import sensor_columns
from neuron_sim.types import SensorType


def _finite_rows(gyro, accel, gyro_bias, accel_bias):
    """``(N,)`` int: 1 where the bias-corrected gyro and accelerometer readings are all finite, else 0."""
    finite = np.isfinite(gyro).all(axis=(1, 2)) & np.isfinite(accel).all(axis=(1, 2))
    for bias in (gyro_bias, accel_bias):
        if isinstance(bias, np.ndarray) and bias.shape == (len(gyro), 3):
            finite &= np.isfinite(bias).all(axis=1)
    return finite.astype(np.int64)


def run(sensordata, sensor_type, sensor_adr, name_sensoradr, names, opt, device, *, state=None,
        gyro_sensor=None, accelerometer_sensor=None, dt=None, **options):
    """Integrate the current gyro and accelerometer readings into the caller's preintegrated delta.

    One interval per call: the readings of ``gyro_sensor`` and ``accelerometer_sensor`` (id, full name,
    or scene short name such as ``"gyro"`` for ``"drone/gyro"``; default the first gyro and first
    accelerometer in the whole model, which in a multi-robot scene may belong to another robot, so name
    them there) hold for ``dt`` (default the model
    timestep, for one call per step), with time edges ``0`` and ``dt`` (only edge differences
    matter). ``state`` is the previous ``ImuDelta`` (None starts a new reference). ``options`` are
    the keyword arguments of ``view_imu_preintegration`` (``gyro_bias``, ``accel_bias``,
    ``reset``, ``length``). Returns the ``ImuDelta``; nothing is written to the simulation.

    Unless the caller gives ``length``, an environment whose gyro or accelerometer reading (less its
    bias, when one is given) is not all finite, because its state blew up, skips the interval: its delta
    is held as it was (a new reference when ``state`` is None or ``reset`` is set), and its ``elapsed``
    does not grow by ``dt``, which is how a caller sees it. The other environments integrate as usual.
    """
    table = (sensor_type, sensor_adr, name_sensoradr, names)
    gyro = np.ascontiguousarray(sensordata[:, None, sensor_columns(*table, SensorType.GYRO, gyro_sensor)])
    accel = np.ascontiguousarray(
        sensordata[:, None, sensor_columns(*table, SensorType.ACCELEROMETER, accelerometer_sensor)])
    dt = opt.timestep if dt is None else dt
    time = np.zeros((len(sensordata), 2), sensordata.dtype)
    time[:, 1] = dt
    if options.get('length') is None:
        options['length'] = _finite_rows(gyro, accel, options.get('gyro_bias'), options.get('accel_bias'))
    return ops.run('view_imu_preintegration', time, gyro, accel, state, device=device, **options)
