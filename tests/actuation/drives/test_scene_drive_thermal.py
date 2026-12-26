"""Independent scene tables and first-step checks against drive_thermal."""

from dataclasses import replace

import numpy as np
import pytest

from neuron_sim.actuation.drives.scene_drive_thermal import DriveThermal, load_drive_thermal
from neuron_sim.actuation.drives.drive_thermal import reference as drive_thermal

NAMES = ('/right/axis', 'idle', '/left/axis', 'off')
LEFT = DriveThermal(lower=-3, upper=7, ambient=15, capacity=10, conductance=0,
                    loss_coeff=0.5, onset=50, cutoff=90, temperature=[20, 70, 95])
RIGHT = DriveThermal(lower=-4000, upper=8000, ambient=293.15, capacity=0.004,
                     conductance=1500, loss_coeff=0.002, onset=313.15, cutoff=353.15,
                     temperature=[333.15, 303.15, 358.15], valid=[True, False, True],
                     temperature_unit='K', torque_unit='mNm', energy_unit='kJ', power_unit='mW')
RECORDS = {'/left/axis': LEFT, 'off': replace(LEFT, enabled=False, temperature=88), '/right/axis': RIGHT}


def reference(dtype):
    return dict(lower=np.array([-4, 0, -3, -3], dtype), upper=np.array([8, 0, 7, 7], dtype),
                ambient=np.array([20, 0, 15, 15], dtype), capacity=np.array([4, 1, 10, 10], dtype),
                conductance=np.array([1.5, 0, 0, 0], dtype), loss_coeff=np.array([2, 0, 0.5, 0.5], dtype),
                onset=np.array([40, 0, 50, 50], dtype), cutoff=np.array([80, 1, 90, 90], dtype),
                temperature=np.array([[60, 0, 20, 88], [30, 0, 70, 88], [85, 0, 95, 88]], dtype),
                enabled=np.array([[True, False, True, False], [False, False, True, False],
                                  [True, False, True, False]]))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_order_units_and_initial_state(dtype):
    table = load_drive_thermal(NAMES, RECORDS, 3, dtype=dtype)
    assert table.actuator_names == NAMES
    for field, expected in reference(dtype).items():
        np.testing.assert_array_equal(getattr(table.inputs, field), expected, strict=True, err_msg=field)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_first_step(dtype):
    table = load_drive_thermal(NAMES, RECORDS, 3, dtype=dtype)
    command = np.array([[10, -1, -7, 18], [-12, 2, 5, -9], [5, 3, -3, 2]], dtype)
    actual = drive_thermal.run(candidate_force=command, dt=0.25, **table.inputs._asdict())
    expected = drive_thermal.run(candidate_force=command, dt=0.25, **reference(dtype))
    for result, direct in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(result, direct, strict=True)
    np.testing.assert_array_equal(actual.actuator_force, [[4, -1, -3, 18], [-12, 2, 3.5, -9], [0, 3, 0, 2]])
    np.testing.assert_array_equal(actual.heat, [[8, 0, 1.125, 0], [0, 0, 1.53125, 0], [0, 0, 0, 0]])
    np.testing.assert_array_equal(actual.temperature[:, 3], 88)
    assert actual.temperature[1, 0] == 30
    assert actual.derated.tolist() == [[True, False, False, False], [False, False, True, False],
                                      [True, False, True, False]]


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_environment_groups_and_independent_storage(nenv):
    group = np.arange(nenv) % 3
    initial = np.array([12, 53, 76], np.float32)[group]
    valid = group != 1
    records = {'one': replace(LEFT, temperature=initial, valid=valid),
               'two': replace(LEFT, temperature=-10, valid=False)}
    inputs = load_drive_thermal(['two', 'one'], records, nenv).inputs
    initial[:] = 0
    valid[:] = False
    assert inputs.temperature.dtype == np.float32
    np.testing.assert_array_equal(inputs.temperature[:, 1], np.array([12, 53, 76])[group])
    np.testing.assert_array_equal(inputs.enabled[:, 1], group != 1)
    np.testing.assert_array_equal(inputs.temperature[:, 0], -10)
    assert not inputs.enabled[:, 0].any()
    inputs.temperature[0, 0] = 99
    np.testing.assert_array_equal(inputs.temperature[1:, 0], -10)


def test_empty_actuator_axis():
    inputs = load_drive_thermal([], {}, 7).inputs
    assert inputs.capacity.shape == (0,)
    assert inputs.enabled.shape == inputs.temperature.shape == (7, 0)


def test_zero_losses_and_zero_limits():
    record = replace(LEFT, lower=0, upper=0, loss_coeff=0)
    inputs = load_drive_thermal(['one'], {'one': record}, 3).inputs
    result = drive_thermal.run(candidate_force=np.ones((3, 1), np.float32), dt=1, **inputs._asdict())
    np.testing.assert_array_equal(result.temperature[:, 0], [20, 70, 95])
    np.testing.assert_array_equal(result.actuator_force, 0)


@pytest.mark.parametrize('names', [('one', 'one'), (' ',), ('other',), 'one'])
def test_bad_identity(names):
    with pytest.raises(ValueError):
        load_drive_thermal(names, {'one': LEFT}, 3)


@pytest.mark.parametrize('changes', [
    dict(capacity=0), dict(capacity=-1, enabled=False), dict(conductance=-1), dict(loss_coeff=-1),
    dict(lower=1), dict(upper=-1), dict(onset=90), dict(cutoff=49), dict(cutoff=50.00000001),
    dict(ambient=np.nan), dict(upper=np.inf), dict(capacity=1e40), dict(conductance=[1]),
    dict(temperature=[0, 1, np.inf]), dict(temperature=[1]), dict(temperature=[[1], [2], [3]]),
    dict(valid=[1, 0, 1]), dict(valid=[False]), dict(enabled=1), dict(enabled=[True] * 3),
    dict(temperature_unit='F'), dict(energy_unit='Wh'), dict(torque_unit='N'), dict(power_unit='J'),
])
def test_invalid_record(changes):
    with pytest.raises(ValueError):
        load_drive_thermal(['one'], {'one': replace(LEFT, **changes)}, 3)


@pytest.mark.parametrize('nenv', [True, 0, -1, 3.5])
def test_bad_environment_count(nenv):
    with pytest.raises(ValueError):
        load_drive_thermal(['one'], {'one': LEFT}, nenv)


def test_bad_precision():
    with pytest.raises(ValueError):
        load_drive_thermal(['one'], {'one': LEFT}, 3, dtype=np.float16)
