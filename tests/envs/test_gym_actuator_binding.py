"""Check raw control routing independently of activation and force computation."""

from dataclasses import replace

import numpy as np
import pytest

from neuron_sim.envs.gym_batch import GymBatch
from neuron_sim.runtime import launcher, loader
from neuron_sim.envs.gym_actuator_binding import ActionChannel, bind_action, gym_action
from neuron_sim.actuation.core.general_drive_step.static import BINDING, with_chambers

XML = '''<mujoco><option timestep="0.125" gravity="0 0 0"/>
  <worldbody><body><joint name="slide" type="slide"/><geom size="0.5" mass="1"/></body></worldbody>
  <actuator>
    <motor joint="slide"/>
    <general joint="slide" dyntype="integrator" ctrlrange="-1 1"/>
    <motor joint="slide"/>
    <general joint="slide" dyntype="filter" dynprm="0.5"/>
    <motor joint="slide"/>
  </actuator></mujoco>'''
CHANNELS = (ActionChannel(1, 4), ActionChannel(2, 1), ActionChannel(0, 3))


@pytest.fixture
def model():
    return loader.put_model(loader.compile_source(XML))


def _initial(model, nenv, dtype):
    data = loader.make_data(model, nenv, dtype)
    for offset, field in enumerate(('ctrl', 'act', 'act_dot'), 1):
        array = getattr(data, field)
        array[:] = offset + np.arange(array.size).reshape(array.shape) / 256
    return data


def _check_inputs(before, result, expected):
    assert 'ctrl' in BINDING.reads and 'ctrl' not in BINDING.writes
    for name in BINDING.reads:
        reference = expected if name == 'ctrl' else before[name]
        np.testing.assert_array_equal(getattr(result, name), reference, strict=True, err_msg=name)


@pytest.mark.parametrize('nenv', [1, 7, 128, 129])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_drive_inputs(model, nenv, dtype):
    data = _initial(model, nenv, dtype)
    before = {name: getattr(data, name).copy() for name in BINDING.reads}
    ids = np.arange(nenv)[::-1]
    action = np.arange(nenv * 3, dtype=dtype).reshape(nenv, 3) / 32 - 2
    expected = before['ctrl'].copy()
    for row, env in enumerate(ids):
        expected[env, 3], expected[env, 4], expected[env, 1] = action[row]
    result = bind_action(model, data, action, CHANNELS, env_ids=ids)
    action.fill(99)
    _check_inputs(before, data, before['ctrl'])
    _check_inputs(before, result, expected)
    driven = launcher.run_segment(model, result, BINDING.segment, device='reference')
    np.testing.assert_array_equal(driven.act_dot[:, 0], expected[:, 1].clip(-1, 1), strict=True)
    np.testing.assert_array_equal(driven.act_dot[:, 1], 2 * (expected[:, 3] - before['act'][:, 1]), strict=True)
    np.testing.assert_array_equal(driven.actuator_force[:, 4], expected[:, 4], strict=True)


def test_gym_partial_tail():
    batch = GymBatch(XML, 129)
    ctrl = np.arange(129 * 5, dtype=np.float32).reshape(129, 5) / 1024
    history = np.full((129, 2), 0.25, np.float32)
    batch.sim.write(ctrl=ctrl, act=history)
    action = np.array([[1, -2, 3], [np.nan] * 3, [4, 5, -6], [7, 8, 9], [np.inf] * 3], np.float32)
    full = gym_action(batch, action, CHANNELS, env_ids=[128, -1, 0, 127, 0],
                      valid=[True, False, True, True, False])
    expected = ctrl.copy()
    expected[128, [1, 3, 4]] = [3, 1, -2]
    expected[0, [1, 3, 4]] = [-6, 4, 5]
    expected[127, [1, 3, 4]] = [9, 7, 8]
    np.testing.assert_array_equal(batch.sim.read('ctrl')['ctrl'], ctrl, strict=True)
    np.testing.assert_array_equal(batch.sim.read('act')['act'], history, strict=True)
    batch.step(full)
    state = batch.sim.read('ctrl', 'act')
    np.testing.assert_array_equal(state['ctrl'], expected, strict=True)
    np.testing.assert_array_equal(state['act'][:, 0], 0.25 + expected[:, 1].clip(-1, 1) / 8, strict=True)
    next_action = gym_action(batch, np.zeros((1, 1), np.float32), [ActionChannel(0, 2)], env_ids=[128])
    expected[128, 2] = 0
    np.testing.assert_array_equal(next_action, expected, strict=True)


def test_chambers_and_permuted_addresses(model):
    mixed = with_chambers(model, [4, 0], area=[[1, 1]] * 2, volume0=[[4, 4]] * 2,
                          bulk_modulus=[2, 2], valve_coef=[1, 1], leak_coef=[0, 0],
                          forcerange=[[-5, 5]] * 2, supply_pressure=8, return_pressure=1)
    mixed = replace(mixed, arrays=dict(mixed.arrays, actuator_ctrladr=np.array([3, 4, 0, 2, 1])))
    data = _initial(mixed, 2, np.float32)
    before = {name: getattr(data, name).copy() for name in BINDING.reads}
    action = np.array([[1, 2, 3, 4, 5], [-5, -4, -3, -2, -1]], np.float32)
    channels = [ActionChannel(axis, axis) for axis in range(5)]
    result = bind_action(mixed, data, action, channels)
    _check_inputs(before, result, action[:, [2, 4, 3, 0, 1]])


def test_partial_multislot_layout(model):
    model = replace(model, sizes=dict(model.sizes, nu=7), arrays=dict(
        model.arrays, actuator_ctrladr=np.array([0, 1, 4, 5, 6]), actuator_ctrlnum=np.array([1, 3, 1, 1, 1])))
    data = _initial(model, 1, np.float32)
    expected = data.ctrl.copy()
    expected[0, [3, 1]] = [-1, 0]
    result = bind_action(model, data, np.array([[-1, 0]], np.float32),
                         [ActionChannel(0, 1, 3), ActionChannel(1, 1, 1)])
    np.testing.assert_array_equal(result.ctrl, expected, strict=True)


@pytest.mark.parametrize('nenv,ids', [(0, None), (7, []), (7, None)])
def test_empty_selection_or_channels(model, nenv, ids):
    data = _initial(model, nenv, np.float32)
    channels = () if ids is None else CHANNELS
    action = np.empty((nenv if ids is None else 0, len(channels)), np.float32)
    result = bind_action(model, data, action, channels, env_ids=ids)
    np.testing.assert_array_equal(result.ctrl, data.ctrl, strict=True)
    assert result.ctrl is not data.ctrl


@pytest.mark.parametrize('channels,error', [
    ([ActionChannel(0, 1), ActionChannel(1, 1, 1)], 'duplicate ctrl'),
    ([ActionChannel(0, 1), ActionChannel(0, 2)], 'duplicate action'),
    ([ActionChannel(-1, 0)], 'axis'), ([ActionChannel(1, 0)], 'axis'),
    ([ActionChannel(0, -1)], 'actuator_id'), ([ActionChannel(0, 5)], 'actuator_id'),
    ([ActionChannel(0, 1, 0)], 'outside'), ([ActionChannel(0, 3, 4)], 'outside'),
    ([ActionChannel(0, 0, 5)], 'ctrl_index'), ([ActionChannel(0, True)], 'integer'),
    *[([ActionChannel(0, 1, source=name)], 'ctrl input')
      for name in ('act', 'act_dot', 'actuator_length', 'actuator_force', 'qpos')],
])
def test_reject_channel(model, channels, error):
    data = _initial(model, 1, np.float32)
    before = {name: getattr(data, name).copy() for name in BINDING.reads}
    with pytest.raises((TypeError, ValueError), match=error):
        bind_action(model, data, np.zeros((1, len(channels)), np.float32), channels)
    _check_inputs(before, data, before['ctrl'])


@pytest.mark.parametrize('ids,valid', [([0, 0], None), ([-1, 1], None), ([0, 2], None),
    ([0., 1.], None), ([[1, 0]], None), ([True, False], None), ([0, 1], [1, 0]), ([0, 1], [True])])
def test_reject_rows(model, ids, valid):
    data = _initial(model, 2, np.float32)
    with pytest.raises((TypeError, ValueError), match='env|valid'):
        bind_action(model, data, np.zeros((2, 3), np.float32), CHANNELS, env_ids=ids, valid=valid)


@pytest.mark.parametrize('shape,dtype', [((2,), np.float32), ((3, 2), np.float32), ((2, 3, 1), np.float32),
                                         ((2, 4), np.float32), ((2, 3), np.float64)])
def test_reject_action(model, shape, dtype):
    with pytest.raises((TypeError, ValueError), match='action'):
        bind_action(model, _initial(model, 2, np.float32), np.zeros(shape, dtype), CHANNELS)


def test_reject_wrong_control_width(model):
    data = _initial(model, 2, np.float32)
    with pytest.raises(ValueError, match='ctrl layout'):
        bind_action(model, data.replace(ctrl=data.act), np.zeros((2, 3), np.float32), CHANNELS)


def test_all_padding(model):
    data = _initial(model, 1, np.float32)
    before = {name: getattr(data, name).copy() for name in BINDING.reads}
    result = bind_action(model, data, np.full((2, 3), np.nan, np.float32), CHANNELS,
                         env_ids=[-1, -1], valid=[False, False])
    _check_inputs(before, result, before['ctrl'])


@pytest.mark.parametrize('field,values', [('actuator_ctrladr', [0, 1, 1, 3, 4]),
    ('actuator_ctrladr', [0, -1, 2, 3, 4]), ('actuator_ctrlnum', [1, 1, 1, 1, 2]),
    ('actuator_ctrlnum', [1, 0, 1, 1, 1]), ('actuator_ctrladr', [0, 1])])
def test_reject_layout(model, field, values):
    broken = replace(model, arrays={**model.arrays, field: np.array(values)})
    with pytest.raises(ValueError, match='control'):
        bind_action(broken, _initial(model, 1, np.float32), np.zeros((1, 3), np.float32), CHANNELS)


@pytest.mark.parametrize('device', [pytest.param('simulator', marks=pytest.mark.simulator),
                                    pytest.param('trainium', marks=pytest.mark.chip)])
def test_gym_action_on_device_matches_cpu(device):
    nenv = 4
    ctrl = np.arange(nenv * 5, dtype=np.float32).reshape(nenv, 5) / 64
    action = np.array([[1, -2, 3], [4, 5, -6]], np.float32)
    results = {}
    for name in ('cpu', device):
        batch = GymBatch(XML, nenv, name)
        batch.sim.write(ctrl=ctrl)
        results[name] = gym_action(batch, action, CHANNELS, env_ids=[3, 0])
        # Binding reads ctrl only; the batch itself is not changed.
        np.testing.assert_array_equal(batch.sim.read('ctrl')['ctrl'], ctrl, strict=True)
        batch.step(results[name])
        np.testing.assert_array_equal(batch.sim.read('ctrl')['ctrl'], results[name], strict=True)
    expected = ctrl.copy()
    expected[3, [3, 4, 1]] = [1, -2, 3]
    expected[0, [3, 4, 1]] = [4, 5, -6]
    np.testing.assert_array_equal(results['cpu'], expected, strict=True)
    np.testing.assert_array_equal(results[device], expected, strict=True)
