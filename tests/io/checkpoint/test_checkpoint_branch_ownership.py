"""Live storage checks and exact replay of a unit-mass filtered slider."""

import json
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.io.checkpoint.checkpoint_branch_ownership import (
    _empty_resident, check_branch_ownership, restore_branches,
)
from neuron_sim.io.checkpoint.checkpoint_step_extension import restore_state, save_state
from neuron_sim.runtime.accounting import Recorder
from neuron_sim.runtime.device import DeviceData
from neuron_sim.runtime.step_extension import enable, read_state
from neuron_sim.sim import Sim
from tests.runtime.test_step_extension_behaviour import ADVANCE
from tests.runtime.test_step_extension_behaviour import implementations as implementations

XML = '''<mujoco><option gravity="0 0 0" timestep="0.5"/>
<worldbody><body><joint type="slide" name="axis"/><geom mass="1" size="0.1"/></body></worldbody>
<actuator><general joint="axis" dyntype="filter" dynprm="1"/></actuator></mujoco>'''


def _step(state):
    acceleration = state['act'] + state['qfrc_applied']
    velocity = state['qvel'] + acceleration / 2
    result = dict(state, qpos=state['qpos'] + velocity / 2, qvel=velocity,
                  act=(state['act'] + state['ctrl']) / 2, time=state['time'] + 0.5,
                  qacc_warmstart=acceleration)
    if 'memory' in state:
        result['memory'] = state['memory'] + velocity
    return result


def _saved(path, count=3, dtype=np.float32, extended=False):
    source = Sim(XML, count, dtype=dtype)
    row = np.arange(1, count + 1, dtype=dtype)[:, None] / 8
    state = dict(qpos=-row, qvel=2 * row, act=3 * row, ctrl=-2 * row,
                 time=row[:, 0] + 1, qfrc_applied=row / 2, xfrc_applied=np.zeros((count, 2, 6), dtype))
    source.write(**state)
    state.update(eq_active=np.empty((count, 0), bool), mocap_pos=np.empty((count, 0, 3), dtype),
                 mocap_quat=np.empty((count, 0, 4), dtype))
    if extended:
        state['memory'] = 4 * row
        enable(source, ADVANCE, memory=state['memory'])
    source.step()
    save_state(source, path, env_ids=np.arange(count) + 20 if extended else None)
    return source, _step(state)


def _assert_state(sim, expected):
    history = read_state(sim)
    actual = sim.read(*(expected.keys() - history.keys())) | history
    assert actual.keys() == expected.keys()
    for name, value in expected.items():
        np.testing.assert_array_equal(actual[name], value, strict=True, err_msg=name)


@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('first', [0, 1])
def test_interleaved_replay(tmp_path, count, dtype, first):
    path = tmp_path / 'snapshot'
    source, initial = _saved(path, count, dtype)
    original = path.read_bytes()
    branches = restore_branches(source, path)
    expected = [initial, initial]
    for branch in branches:
        _assert_state(branch, initial)
        assert branch._model is source._model
        assert not branch._model.qpos0.flags.writeable
        assert branch._recorder is not source._recorder
        np.testing.assert_array_equal(branch.read('xpos')['xpos'][:, 1, 2], initial['qpos'][:, 0])
    for index in (first, 1 - first, 1 - first, first):
        branch = branches[index]
        offset = (index * 2 - 1) / 4
        for name in ('qpos', 'qvel', 'act', 'qacc_warmstart')[::1 if index else -1]:
            value = expected[index][name] + offset
            if name == 'qacc_warmstart':
                branch._data.qacc_warmstart[:] = value
            else:
                branch.write(**{name: value})
            expected[index] = dict(expected[index], **{name: value})
            _assert_state(branch, expected[index])
            _assert_state(branches[1 - index], expected[1 - index])
        branch.step()
        check_branch_ownership(*branches)
        expected[index] = _step(expected[index])
        _assert_state(branch, expected[index])
        _assert_state(branches[1 - index], expected[1 - index])
        _assert_state(source, initial)
        assert path.read_bytes() == original
    replay = Sim(XML, count, dtype=dtype)
    restore_state(replay, path)
    _assert_state(replay, initial)


@pytest.mark.simulator
def test_simulator_from_unrelated_live_state(tmp_path):
    path = tmp_path / 'snapshot'
    _, initial = _saved(path, 1)
    template = Sim(XML, 1, device='sim')
    sentinel = np.full((1, 1), 19, np.float32)
    template.write(qpos=sentinel)
    left, right = restore_branches(template, path)
    assert left._device == right._device == 'sim'
    left.step()
    _assert_state(left, _step(initial))
    _assert_state(right, initial)
    np.testing.assert_array_equal(template.read('qpos')['qpos'], sentinel, strict=True)


def test_extension_reorder_and_restart(tmp_path):
    path = tmp_path / 'extended'
    source, initial = _saved(path, extended=True)
    template = Sim(XML, 2)
    enable(template, ADVANCE)
    left, right = restore_branches(template, path, env_ids=[22, 20])
    reordered = {name: value[[2, 0]] for name, value in initial.items()}
    left.step(2)
    _assert_state(left, _step(_step(reordered)))
    _assert_state(right, reordered)
    right._data.memory.fill(-4)
    _assert_state(left, _step(_step(reordered)))
    _assert_state(source, initial)
    for branch in restore_branches(template, path, env_ids=[22, 20]):
        _assert_state(branch, reordered)


@pytest.fixture
def pair(tmp_path):
    path = tmp_path / 'extended'
    source, _ = _saved(path, extended=True)
    return restore_branches(source, path, env_ids=[20, 21, 22])


@pytest.mark.parametrize('name', ['qpos', 'qvel', 'act', 'qacc_warmstart', 'memory', 'qacc', 'flags'])
def test_reversed_view(pair, name):
    left, right = pair
    right._data = right._data.replace(**{name: getattr(left._data, name)[::-1]})
    with pytest.raises(ValueError, match=f'shared storage.*{name}'):
        check_branch_ownership(left, right)


@pytest.mark.parametrize('buffer', [False, True])
def test_disjoint_cross_field_slices(pair, buffer):
    left, right = pair
    storage = bytearray(24) if buffer else np.empty(6, np.float32)

    def view():
        return np.frombuffer(storage, np.float32) if buffer else storage.view()

    left._data = left._data.replace(qvel=view()[:3, None])
    right._data = right._data.replace(act=view()[3:, None])
    assert not np.shares_memory(left._data.qvel, right._data.act)
    with pytest.raises(ValueError, match='shared storage.*qvel.*act'):
        check_branch_ownership(left, right)


def test_readonly_view_is_not_metadata(pair):
    left, right = pair
    hidden = left._data.qpos.view()
    hidden.flags.writeable = False
    right._data = right._data.replace(qpos=hidden)
    with pytest.raises(ValueError, match='read-only.*qpos'):
        check_branch_ownership(left, right)


def test_distinct_exporters_of_same_bytes(pair):
    left, right = pair
    alias = np.ctypeslib.as_array(np.ctypeslib.as_ctypes(left._data.qpos))
    assert np.shares_memory(alias, left._data.qpos)
    right._data = right._data.replace(qvel=alias)
    with pytest.raises(ValueError, match='overlapping storage.*qpos.*qvel'):
        check_branch_ownership(left, right)


@pytest.mark.parametrize('name', ['act', 'qacc_warmstart', 'mocap_quat', 'memory'])
def test_missing_live_field(pair, name):
    left, right = pair
    del vars(right._data)[name]
    with pytest.raises(ValueError, match=name):
        check_branch_ownership(left, right)


@pytest.mark.parametrize('name', ['time', 'qacc_warmstart', 'eq_active', 'memory'])
def test_missing_archive_field(tmp_path, name):
    path = tmp_path / 'incomplete'
    source, initial = _saved(path, extended=True)
    line = path.read_bytes().split(b'\n', 1)[0]
    header = json.loads(line)
    fields = [field for field in header['fields'] if field['name'] != name]
    assert len(fields) == len(header['fields']) - 1
    payload = json.dumps(dict(header, fields=fields)).encode() + b'\n'
    payload += b''.join(initial[field['name']].tobytes() for field in fields)
    path.write_bytes(payload + sha256(payload).digest())
    with pytest.raises(ValueError, match='incompatible archive header'):
        restore_branches(source, path, env_ids=[20, 21, 22])
    _assert_state(source, initial)


def test_empty_batch(tmp_path):
    template = Sim(XML, 0)
    path = tmp_path / 'empty'
    save_state(template, path)
    left, right = restore_branches(template, path)
    assert left._data is not right._data
    assert left.read('qpos')['qpos'].shape == (0, 1)


def test_empty_resident_branch_owns_its_containers():
    """An empty trainium batch: the branch copy shares no container, so the resident ownership check passes."""
    data = DeviceData(0, np.float32, {'qpos': ((1,), np.float32)}, {'qpos': []},
                      {'reset': {'memory': np.zeros(1)}, 'external': {'ctrl'}})
    recorder = Recorder()
    branch = _empty_resident(data, recorder)
    assert branch is not data and branch.nenv == 0 and branch.recorder is recorder
    check_branch_ownership(SimpleNamespace(_device='trn', _recorder=Recorder(), _data=data),
                           SimpleNamespace(_device='trn', _recorder=recorder, _data=branch))
    branch.spare['external'].add('qpos')
    branch.spare['reset']['other'] = np.ones(1)
    branch.written.add('qpos')
    assert data.spare['external'] == {'ctrl'} and set(data.spare['reset']) == {'memory'} and not data.written
    with pytest.raises(ValueError, match='shared resident storage'):
        check_branch_ownership(SimpleNamespace(_device='trn', _recorder=Recorder(), _data=data),
                               SimpleNamespace(_device='trn', _recorder=Recorder(), _data=data))
