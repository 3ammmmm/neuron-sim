"""Hand-computed SI drive tables and whole-batch rejection cases."""

from dataclasses import FrozenInstanceError
from math import inf, nan, pi

import numpy as np
import pytest

from neuron_sim.io.usd_physics.usd_joint_drives import JointDrive, read_usd_joint_drives


def test_multi_axis_table():
    records = [
        dict(joint_path='/Z/J', axis='rotX', type='acceleration', enabled=False,
             targetPosition=-90, targetVelocity=360, stiffness=8, damping=2, maxForce=32),
        dict(joint_path='/A/J', axis='transZ', type='force', enabled=True,
             targetPosition=12, targetVelocity=-2, stiffness=5, damping=0, maxForce=6),
        dict(joint_path='/A/J', axis='rotX', type='force', enabled=True,
             targetPosition=180, targetVelocity=-45, stiffness=16, damping=8, maxForce=4),
        dict(joint_path='/A/J', axis='transX', type='acceleration',
             targetPosition=-4, targetVelocity=8, stiffness=0, damping=9, maxForce=12),
    ]
    expected = (
        JointDrive('/A/J', 'rotX', True, 'force', True, pi, -pi / 4, 180 / pi, 90 / pi, 0.25),
        JointDrive('/A/J', 'transX', False, 'acceleration', None, -1, 2, 0, 9, 3),
        JointDrive('/A/J', 'transZ', False, 'force', True, 3, -0.5, 5, 0, 1.5),
        JointDrive('/Z/J', 'rotX', True, 'acceleration', False, -pi / 2, 2 * pi, 8, 2, 2),
    )
    assert read_usd_joint_drives(records, meters_per_unit=0.25) == expected
    assert read_usd_joint_drives(reversed(records), meters_per_unit=0.25) == expected


def test_unset_zero_and_unlimited_are_distinct():
    records = [
        dict(joint_path='/A', axis='angular', targetVelocity=None),
        dict(joint_path='/B', axis='linear', enabled=False, targetPosition=0, targetVelocity=0,
             stiffness=0, damping=0, maxForce=0),
        dict(joint_path='/C', axis='linear', targetPosition=-50, maxForce=inf),
        dict(joint_path='/D', axis='angular', type='acceleration', maxForce=inf),
    ]
    assert read_usd_joint_drives(records) == (
        JointDrive('/A', 'angular', True, None, None, None, None, None, None, None),
        JointDrive('/B', 'linear', False, None, False, 0, 0, 0, 0, 0),
        JointDrive('/C', 'linear', False, None, None, -0.5, None, None, None, inf),
        JointDrive('/D', 'angular', True, 'acceleration', None, None, None, None, None, inf),
    )


@pytest.mark.parametrize('axis', ['angular', 'rotX', 'rotY', 'rotZ', 'linear', 'transX', 'transY', 'transZ'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_axis_units_and_implicit_force(axis, dtype):
    record = dict(joint_path='/J', axis=axis, targetPosition=dtype(-180), targetVelocity=dtype(90),
                  stiffness=dtype(4), damping=dtype(2), maxForce=dtype(12))
    (row,) = read_usd_joint_drives([record], meters_per_unit=dtype(0.5))
    angular = axis in ('angular', 'rotX', 'rotY', 'rotZ')
    assert (row.joint_path, row.axis, row.angular, row.mode, row.enabled) == ('/J', axis, angular, None, None)
    expected = (-pi, pi / 2, 180 / pi, 90 / pi, 3) if angular else (-90, 45, 4, 2, 6)
    actual = (row.target_position, row.target_velocity, row.stiffness, row.damping, row.max_force)
    if dtype is np.float64:
        assert all(isinstance(value, dtype) for value in actual)
        assert actual == expected
    else:
        _check_float32(actual, expected)


def _check_float32(actual, expected):
    assert all(isinstance(value, np.float32) for value in actual)
    reference = np.asarray(expected, dtype=np.float64)
    error = np.abs(np.asarray(actual, dtype=np.float64) - reference)
    ratio = error / ((np.abs(reference) + 1) * (16 * np.finfo(np.float32).eps))
    assert np.all(ratio <= 1)


def test_float32_rounds_before_target_multiplication():
    record = dict(joint_path='/J', axis='angular', targetPosition=np.float32(27))
    (row,) = read_usd_joint_drives([record])
    _check_float32([row.target_position], [3 * pi / 20])
    assert row.target_position == np.float32(27 * float(np.float32(pi / 180)))
    assert row.target_position != np.float32(3 * pi / 20)


@pytest.mark.parametrize('mode', ['force', 'acceleration'])
def test_float32_nonbinary_stage_units(mode):
    fields = dict(joint_path='/J', type=mode, targetPosition=np.float32(45), targetVelocity=np.float32(-30),
                  stiffness=np.float32(7), damping=np.float32(3), maxForce=np.float32(13))
    angular, linear = read_usd_joint_drives([dict(fields, axis='transY'), dict(fields, axis='rotZ')],
                                            meters_per_unit=np.float32(0.1))
    gains = (12.6 / pi, 5.4 / pi) if mode == 'force' else (7, 3)
    _check_float32((angular.target_position, angular.target_velocity, angular.stiffness,
                    angular.damping, angular.max_force), (pi / 4, -pi / 6, *gains, 0.13))
    _check_float32((linear.target_position, linear.target_velocity, linear.stiffness,
                    linear.damping, linear.max_force), (4.5, -3, 7, 3, 1.3))


def test_float32_overflow_is_not_an_unlimited_drive():
    record = dict(joint_path='/J', axis='linear', maxForce=np.float32(inf))
    (row,) = read_usd_joint_drives([record], meters_per_unit=np.float32(2))
    assert isinstance(row.max_force, np.float32) and row.max_force == inf
    with pytest.raises(ValueError, match='maxForce'):
        read_usd_joint_drives([record, dict(record, axis='transY', maxForce=np.finfo(np.float32).max)],
                              meters_per_unit=np.float32(2))


def test_precision_is_local_to_each_row():
    record = dict(joint_path='/J', axis='linear', targetPosition=5, damping=0)
    single, double = read_usd_joint_drives([record, dict(record, axis='transX', damping=np.float64(3))],
                                           meters_per_unit=np.float32(0.25))
    _check_float32((single.target_position, single.damping), (1.25, 0))
    assert single.damping == 0
    assert isinstance(double.target_position, np.float64)
    assert (double.target_position, double.damping) == (1.25, 3)


def test_static_snapshot():
    assert read_usd_joint_drives([]) == ()
    source = dict(joint_path='/J', axis='linear', targetPosition=100)
    (row,) = read_usd_joint_drives([source])
    assert source['targetPosition'] == 100
    source['targetPosition'] = 200
    assert row.target_position == 1
    with pytest.raises(FrozenInstanceError):
        row.target_position = 3


def test_duplicate_even_if_disabled():
    drive = dict(joint_path='/J', axis='rotZ', enabled=True)
    with pytest.raises(ValueError, match='duplicate'):
        read_usd_joint_drives([drive, dict(drive, axis='rotY'), dict(drive, enabled=False)])


@pytest.mark.parametrize('batch', [None, '', {}, b''])
def test_malformed_batch_is_not_an_empty_table(batch):
    with pytest.raises(ValueError):
        read_usd_joint_drives(batch)


@pytest.mark.parametrize('unit', [0, -1, nan, inf, -inf, True, '1', None])
def test_bad_units_even_without_drives(unit):
    with pytest.raises(ValueError, match='meters_per_unit'):
        read_usd_joint_drives([], meters_per_unit=unit)


@pytest.mark.parametrize('invalid', [
    {}, None, {'axis': 'linear'}, {'joint_path': '/J'},
    *[dict(joint_path=path, axis='linear') for path in ('', '/', 'J', '/A//B', '/J/', '/J.attr', '/A/../B')],
    *[dict(joint_path='/J', axis=axis) for axis in ('rot', 'X', 'transW', None)],
    *[dict(joint_path='/J', axis='rotX', enabled=False, **fields) for fields in (
        {'type': 'torque'}, {'type': ''}, {'type': 1}, {'targetPos': 1}, {'targetPosition': True},
        {'targetVelocity': '90'}, {'stiffness': -1}, {'damping': -0.1}, {'maxForce': -1}, {'maxForce': -inf},
        {'maxForce': nan}, {'targetPosition': nan}, {'targetVelocity': inf}, {'stiffness': inf}, {'damping': nan},
        {'stiffness': 1e308}, {'maxForce': 1e308},
    )],
    dict(joint_path='/J', axis='linear', enabled=0),
])
def test_bad_late_record_rejects_whole_batch(invalid):
    first = dict(joint_path='/First', axis='linear', targetPosition=5)
    with pytest.raises(ValueError):
        read_usd_joint_drives(iter([first, invalid]), meters_per_unit=2)
    assert first == {'joint_path': '/First', 'axis': 'linear', 'targetPosition': 5}
    assert read_usd_joint_drives([first], meters_per_unit=2) == (
        JointDrive('/First', 'linear', False, None, None, 10, None, None, None, None),
    )
