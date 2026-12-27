"""Check the free PBD step from particle impulses and expanded displacements, then compare real NKI launches
with the standalone prediction.
"""

from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from tests.support import fixtures as testing


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _reference(dt, position, velocity, inv_mass, force, gravity, valid):
    speed = np.zeros_like(velocity)
    target = np.zeros_like(position)
    for index in np.ndindex(valid.shape):
        if not valid[index]:
            continue
        if inv_mass[index] == 0:
            target[index] = position[index]
            continue
        mass = position.dtype.type(1) / inv_mass[index]
        impulse = dt * force[index] + (dt * mass) * gravity
        speed[index] = (mass * velocity[index] + impulse) / mass
        displacement = dt * velocity[index] + (dt / mass) * impulse
        target[index] = position[index] + displacement
    return {'qvel': speed, 'qpos': target}


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('case', ['uniform', 'fall', 'single_force', 'masses', 'mixed', 'zero_step'])
def test_reference_prediction(dtype, nenv, case):
    rng = np.random.default_rng(502)
    shape = (nenv, 5, 3)
    position, velocity, force = rng.uniform(-2, 2, (3, *shape)).astype(dtype)
    gravity = np.array([0.4, -1.3, -9.81], dtype=dtype)
    inv_mass = np.tile(np.array([2, 0.25, 1, 0.4, 3], dtype=dtype), (nenv, 1))
    valid = np.ones(shape[:2], dtype=bool)
    dt = dtype(0 if case == 'zero_step' else 0.125)
    if case in ('uniform', 'fall'):
        force.fill(0)
    if case in ('uniform', 'single_force', 'masses'):
        gravity.fill(0)
    if case == 'single_force':
        force.fill(0)
        force[-1, 3] = (7, -4, 2)
    if case == 'masses':
        force[:] = (2, -3, 5)
    if case in ('mixed', 'zero_step'):
        inv_mass[:, 1] = 0
        valid[:, 2] = False
        valid[1::2, 1] = False
        inv_mass[::3, 3] = 0
        force[~valid] = np.inf
        velocity[~valid] = np.nan

    expected = _reference(dt, position, velocity, inv_mass, force, gravity, valid)
    inputs = position, velocity, inv_mass, force, gravity, valid
    snapshots = [array.copy() for array in inputs]
    with np.errstate(all='raise'):
        result = pbd_predict(dt, *inputs)
    for array, before in zip(inputs, snapshots, strict=True):
        np.testing.assert_array_equal(array, before)
    np.testing.assert_array_equal(result.original_position, position, strict=True)
    assert not np.shares_memory(result.original_position, position)
    assert not np.shares_memory(result.original_position, result.predicted_position)
    fixed = valid & (inv_mass == 0)
    np.testing.assert_array_equal(result.fixed, fixed, strict=True)
    np.testing.assert_array_equal(result.dynamic, valid & ~fixed, strict=True)
    np.testing.assert_array_equal(result.predicted_position[fixed], position[fixed])
    np.testing.assert_array_equal(result.predicted_position[~valid], 0)
    np.testing.assert_array_equal(result.predicted_velocity[fixed | ~valid], 0)
    if dt == 0:
        np.testing.assert_array_equal(result.predicted_position[valid], position[valid])
        np.testing.assert_array_equal(result.predicted_velocity[result.dynamic], velocity[result.dynamic])
    actual = {'qvel': result.predicted_velocity, 'qpos': result.predicted_position}
    testing.assert_fields(actual, expected, 'integrate_euler', dtype=dtype)


def _inputs(nenv, case):
    rng = np.random.default_rng(102)
    position, velocity, force = rng.uniform(-2, 2, (3, nenv, 5, 3)).astype(np.float32)
    inv_mass = np.tile(np.array([0.25, 2, 1, 3, 0.4], np.float32), (nenv, 1))
    gravity = np.array([0.5, -1, -8], np.float32)
    valid = np.ones_like(inv_mass, dtype=bool)
    if case in ('rest', 'fall', 'single_force'):
        velocity.fill(0)
        force.fill(0)
    if case in ('rest', 'single_force', 'masses'):
        gravity.fill(0)
    if case == 'single_force':
        force[-1, 1] = (8, -4, 2)
    if case == 'masses':
        force[:] = (2, -3, 5)
    if case in ('mixed', 'zero_step', 'isolation'):
        inv_mass[:, 0] = 0
        velocity[:, 0] = (12, -4, 7)
        force[:, 0] = (-9, 1, 13)
        valid[:, 2] = False
        valid[1::2, 3] = False
        inv_mass[::3, 3] = 0
        force[~valid] = np.inf
        velocity[~valid] = np.nan
        inv_mass[:, 2] = np.nan
    return np.float32(0 if case == 'zero_step' else 0.125), position, velocity, inv_mass, force, gravity, valid


def _check(inputs):
    from neuron_sim.runtime import executor

    from neuron_sim.pbd.core.pbd_predict import kernel

    expected = pbd_predict(*inputs)
    before = [array.copy() for array in inputs]
    position, valid = inputs[1], inputs[-1]
    with patch.object(executor, 'launch', wraps=executor.launch) as launched:
        actual = kernel.pbd_predict(*inputs)
    assert launched.call_count == (len(position) + 127) // 128
    for array, snapshot in zip(inputs, before, strict=True):
        np.testing.assert_array_equal(array, snapshot, strict=True)
    for name in ('original_position', 'dynamic', 'fixed'):
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name), strict=True)
    assert not np.shares_memory(actual.original_position, position)
    assert not np.shares_memory(actual.original_position, actual.predicted_position)
    np.testing.assert_array_equal(actual.predicted_position[actual.fixed], position[actual.fixed])
    np.testing.assert_array_equal(actual.predicted_velocity[~actual.dynamic], 0)
    np.testing.assert_array_equal(actual.predicted_position[~valid], 0)
    assert actual.predicted_position.dtype == actual.predicted_velocity.dtype == np.float32
    testing.assert_fields({'qpos': actual.predicted_position, 'qvel': actual.predicted_velocity},
                          {'qpos': expected.predicted_position, 'qvel': expected.predicted_velocity},
                          'integrate_euler', dtype=np.float32)
    return actual


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('case', ['rest', 'fall', 'single_force', 'masses', 'mixed', 'zero_step', 'isolation'])
def test_kernel_prediction(nenv, case):
    inputs = _inputs(nenv, case)
    actual = _check(inputs)
    position = inputs[1]
    if case == 'single_force':
        displacement = np.array([0.25, -0.125, 0.0625], np.float32)
        np.testing.assert_array_equal(actual.predicted_position[-1, 1], position[-1, 1] + displacement)
    if case == 'fall':
        np.testing.assert_array_equal(actual.predicted_velocity[..., 2], -1)
    if case == 'mixed':
        np.testing.assert_array_equal(actual.predicted_position[:, 0], position[:, 0])
        np.testing.assert_array_equal(actual.predicted_velocity[:, 0], 0)
    if case == 'isolation':
        position[-1, 1] += 10
        inputs[3][-1, 1] = 0
        inputs[-1][-1, 0] = False
        changed = _check(inputs)
        for first, second in zip(actual, changed, strict=True):
            np.testing.assert_array_equal(first[:-1], second[:-1], strict=True)
            assert not np.array_equal(first[-1], second[-1])


@pytest.mark.simulator
def test_launch_resources():
    from neuron_sim.pbd.core.pbd_predict import kernel

    leaf = kernel.build(5)
    assert leaf.segment == 'pbd_predict' and leaf.G == 1
    assert leaf.instructions['DMA'] == len(leaf.reads) + len(leaf.writes)
    assert leaf.instructions['Vector'] > 0
    assert 0 < leaf.sbuf_peak <= kernel.conv.CAPACITY
