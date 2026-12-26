"""sensor_calibration_batch switched on with Options: the gyro and accelerometer spans against the operator."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops, sensors
from tests.sensors.wiring.test_imu_noise_process import IMU
from tests.sensors.wiring.test_observation_noise import NENV, STEPS, paired, raw

CALIBRATION = ('matrix', 'reference', 'zero', 'offset_slope', 'gain', 'gain_slope')


def calibration(rng, offset=0.):
    original = dict(matrix=np.stack([np.eye(3)] * 2) + rng.uniform(-.4, .4, (2, 3, 3)),
                    reference=np.array([20., 26.]) + offset)
    for name, base in (('zero', 0.), ('offset_slope', 0.), ('gain', 1.), ('gain_slope', 0.)):
        original[name] = base + rng.uniform(-.05, .05, (2, 3))
    return original


def test_sensor_calibration_batch_step():
    rng = np.random.default_rng(670)
    original, replacement = calibration(rng), calibration(rng, 3.)
    group = np.array([1, 0])
    options = sensors.Options(sensor_calibration_batch=dict(sensors=('gyro', 'accelerometer'), group=group,
                                                            original=original))
    plain, calibrated = paired(options, IMU)
    run = ops.reference('sensor_calibration_batch')
    solver = calibrated.solver('sensors')
    as32 = {name: value.astype(np.float32) for name, value in original.items()}
    swap = {name: np.repeat(value.astype(np.float32)[None], NENV, axis=0) for name, value in replacement.items()}
    state = {name: np.repeat(value[None], NENV, axis=0) for name, value in as32.items()}
    spans = np.array([[0, 1, 2], [3, 4, 5]])
    for step in range(STEPS):
        temperature = rng.uniform(15, 35, (NENV, 2)).astype(np.float32)
        solver.write(sensor_calibration_temperature=temperature)
        recalibrate = np.zeros((NENV, 2), np.bool_)
        if step == 2:
            recalibrate[1] = True
            solver.write(sensor_calibration_recalibrate=recalibrate,
                         **{f'sensor_calibration_replacement_{name}': value for name, value in swap.items()})
        plain.step()
        calibrated.step()
        ideal = raw(plain)
        reading, valid, state = run(ideal[:, spans], temperature, group, as32, state=state,
                                    replacement=swap if step == 2 else None,
                                    recalibrate=recalibrate if step == 2 else None)
        expected = ideal.copy()
        expected[:, spans] = reading
        names = [f'sensor_calibration_state_{name}' for name in CALIBRATION]
        read = solver.read('sensor_raw', 'sensor_calibration_valid', 'sensor_calibration_recalibrate', *names)
        for name in CALIBRATION:
            assert_array_equal(read[f'sensor_calibration_state_{name}'], state[name])
        assert_array_equal(read['sensor_calibration_valid'], valid)
        assert not read['sensor_calibration_recalibrate'].any()
        assert_array_equal(read['sensor_raw'], expected)
        assert_array_equal(calibrated.read('sensordata')['sensordata'], expected)
    solver.reset([1])
    restored = solver.read('sensor_calibration_state_gain', env_ids=[1])['sensor_calibration_state_gain']
    assert_array_equal(restored[0], as32['gain'])
