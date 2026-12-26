from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.envs.scene import Scene
from neuron_sim.envs.gym_batch import GymBatch
from neuron_sim.envs.batch_action_addresses import scene_addresses, gym_addresses, backend_addresses
from neuron_sim.envs.scene_control_transaction import ControlRequest
from neuron_sim.envs.scene_entity_binding import bind_entities
from neuron_sim.envs.gym_actuator_binding import ActionChannel, gym_action
from neuron_sim.runtime.loader import put_model
from neuron_sim.envs.joint_backend import JointBackend


DRIVES = {
    'lag': '<general name="lag" joint="slide" dyntype="filter" dynprm=".5"/>',
    'motor': '<motor name="motor" joint="slide"/>',
    'sum': '<general name="sum" joint="slide" dyntype="integrator"/>',
    'other': '<motor name="other" joint="hinge"/>',
}


def _source(order=tuple(DRIVES)):
    return mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody>
        <body name="base"><joint name="hinge"/><geom size=".1"/></body>
        <body name="arm" pos="2 0 0"><joint name="slide" type="slide"/><geom size=".1"/></body>
        </worldbody><actuator>{''.join(DRIVES[name] for name in order)}</actuator></mujoco>''')


def _bindings(source, nenv):
    scene = Scene(source, nenv)
    return bind_entities(put_model(source), [scene.get_entity(name) for name in ('arm', 'base')], nenv=nenv)


def _check(plan, source, baseline, blocks):
    expected = baseline.copy()
    inverse = np.full(expected.shape, -1, np.intp)
    offset = 0
    for forward, (rows, names, values) in zip(plan.action_to_ctrl, blocks, strict=True):
        for local, row in enumerate(rows):
            for axis, name in enumerate(names):
                actuator = source.actuator(name).id
                column = source.actuator_ctrladr[actuator]
                expected[row, column] = values[local, axis]
                inverse[row, column] = offset
                assert forward[local, axis] == row * source.nu + column
                offset += 1
    np.testing.assert_array_equal(plan.ctrl_to_action, inverse, strict=True)
    before = baseline.copy()
    actual = plan.scatter(baseline)
    np.testing.assert_array_equal(actual, expected, strict=True)
    np.testing.assert_array_equal(baseline, before, strict=True)
    for result in plan.gather(actual):
        result[:] = -999
    for result, (_, _, values) in zip(plan.gather(actual + 1), blocks, strict=True):
        np.testing.assert_array_equal(result, values + 1, strict=True)
    np.testing.assert_array_equal(actual, expected, strict=True)
    return actual


@pytest.mark.parametrize('order', [tuple(DRIVES), ('other', 'sum', 'lag', 'motor')])
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('interface', ['gym', 'scene', 'backend'])
def test_named_controls(interface, nenv, order):
    source = _source(order)
    model = put_model(source)
    assert model.na == 2 and model.njnt == 2 and model.nu == 4
    baseline = -1 - np.arange(nenv * source.nu, dtype=np.float32).reshape(nenv, -1)
    rows = np.roll(np.arange(nenv), 2)
    names = ('motor', 'sum', 'lag')
    if interface == 'backend':
        names += ('other',)
    else:
        rows = rows[::2]
    ids = [source.actuator(name).id for name in names]
    action = np.arange(len(rows) * len(names), dtype=np.float32).reshape(len(rows), -1) / 8
    blocks = [(rows, names, action)]
    if interface == 'gym':
        channels = [ActionChannel(axis, actuator) for axis, actuator in enumerate(ids)][::-1]
        plan = gym_addresses(model, nenv, channels, action, env_ids=rows)
        batch = GymBatch(source, nenv)
        batch.sim.write(ctrl=baseline)
        reference = gym_action(batch, action, channels, env_ids=rows)
        np.testing.assert_array_equal(_check(plan, source, baseline, blocks), reference, strict=True)
    elif interface == 'scene':
        bindings = _bindings(source, nenv)
        local = [name for name in order if name != 'other']
        extra = np.array([[37]], np.float32)
        requests = [ControlRequest('arm', action, rows, [local.index(name) for name in names]),
                    ControlRequest('base', extra, [0])]
        blocks.append(([0], ('other',), extra))
        plan = scene_addresses(model, bindings, requests)
        _check(plan, source, baseline, blocks)
    else:
        backend = JointBackend(source, nenv)
        plan = backend_addresses(model, nenv, action, env_ids=rows, actuator_ids=ids)
        ctrl = _check(plan, source, baseline, blocks)
        backend.set_control(ctrl)
        staged = backend_addresses(model, nenv, backend.ctrl)
        backend.write_data_to_sim()
        np.testing.assert_array_equal(staged.scatter(baseline), backend.sim.read('ctrl')['ctrl'], strict=True)


def test_gym_padding_and_snapshot():
    model = put_model(_source())
    ids = np.array([2, -7, 0, 2])
    action = np.array([[4], [np.nan], [6], [100]], np.float32)
    plan = gym_addresses(model, 3, [ActionChannel(0, 2)], action, env_ids=ids, valid=[True, False, True, False])
    ids[:] = 1
    action[:] = 0
    expected = np.full((3, 4), 19, np.float32)
    ctrl = plan.scatter(expected)
    expected[[2, 0], 2] = [4, 6]
    np.testing.assert_array_equal(ctrl, expected, strict=True)
    np.testing.assert_array_equal(plan.action_to_ctrl[0][:, 0], [10, -1, 2, -1])
    np.testing.assert_array_equal(plan.ctrl_to_action[:, 2], [2, -1, 0])
    result, = plan.gather(ctrl)
    np.testing.assert_array_equal(result.mask[:, 0], [False, True, False, True])
    np.testing.assert_array_equal(result.compressed(), [4, 6])


def test_nonidentity_control_intervals():
    model = put_model(_source())
    model = replace(model, arrays={**model.arrays, 'actuator_ctrladr': np.array([2, 0, -1, 1]),
                                   'actuator_ctrlnum': np.array([2, 1, 0, 1])})
    channels = [ActionChannel(1, 0, 3), ActionChannel(0, 0)]
    plan = gym_addresses(model, 1, channels, np.array([[7, 8]], np.float32))
    np.testing.assert_array_equal(plan.scatter(np.ones((1, 4), np.float32)), [[1, 1, 7, 8]])
    with pytest.raises(ValueError):
        gym_addresses(model, 1, [ActionChannel(0, 2)], np.ones((1, 1), np.float32))


def test_permuted_scalar_addresses():
    source = _source()
    model = put_model(source)
    model = replace(model, arrays={**model.arrays, 'actuator_ctrladr': np.array([2, 0, 3, 1])})
    baseline = np.full((1, 4), -1, np.float32)
    requests = [ControlRequest('arm', [[8, 9]], channels=[2, 0])]
    scene = scene_addresses(model, _bindings(source, 1), requests)
    np.testing.assert_array_equal(scene.scatter(baseline), [[-1, -1, 9, 8]])
    action = np.array([[5, 6, 7, 8]], np.float32)
    backend = backend_addresses(model, 1, action, actuator_ids=[3, 0, 1, 2])
    np.testing.assert_array_equal(backend.scatter(baseline), [[7, 5, 6, 8]])


@pytest.mark.parametrize('action, error', [(np.zeros((2, 3), np.float32), ValueError),
                                           (np.zeros((2, 4), np.float64), TypeError)])
def test_backend_bad_batch(action, error):
    with pytest.raises(error):
        backend_addresses(put_model(_source()), 2, action)


@pytest.mark.parametrize('channels', [[], [ActionChannel(0, 1)]])
def test_empty_selection(channels):
    model = put_model(_source())
    plan = gym_addresses(model, 2, channels, np.empty((0, len(channels)), np.float32), env_ids=[])
    baseline = np.arange(8, dtype=np.float32).reshape(2, 4)
    np.testing.assert_array_equal(plan.scatter(baseline), baseline, strict=True)
    assert plan.gather(baseline)[0].shape == (0, len(channels))


@pytest.mark.parametrize('channels, rows', [([ActionChannel(0, 1), ActionChannel(1, 1)], [0]),
                                          ([ActionChannel(0, 1), ActionChannel(0, 2)], [0]),
                                          ([ActionChannel(0, 1, 2)], [0]),
                                          ([ActionChannel(0, 1)], [1, 1]),
                                          ([ActionChannel(0, 1)], [2])])
def test_bad_gym_targets(channels, rows):
    with pytest.raises((ValueError, IndexError)):
        gym_addresses(put_model(_source()), 2, channels, np.zeros((len(rows), len(channels)), np.float32), env_ids=rows)


def test_scene_disjoint_then_conflicting():
    source = _source()
    bindings = _bindings(source, 2)
    model = put_model(source)
    requests = [ControlRequest('arm', [[7]], [1], [0]), ControlRequest('arm', [[9]], [0], [0])]
    plan = scene_addresses(model, bindings, requests)
    np.testing.assert_array_equal(plan.scatter(np.zeros((2, 4), np.float32))[:, 0], [9, 7])
    with pytest.raises(ValueError, match='conflicting'):
        scene_addresses(model, bindings, requests + requests[:1])
    with pytest.raises(ValueError):
        scene_addresses(model, bindings, [ControlRequest('arm', [[1]], [0])])


@pytest.mark.parametrize('rows, ids', [([0], None), ([1, 1], None), (None, [0, 1, 2]), (None, [1, 2, 3, 1])])
def test_backend_requires_complete_permutation(rows, ids):
    with pytest.raises(ValueError):
        backend_addresses(put_model(_source()), 2, np.zeros((2, 4), np.float32), env_ids=rows, actuator_ids=ids)
