"""One branch from a checkpoint: it owns its storage, and the template never changes."""

import json
from hashlib import sha256

import numpy as np
import pytest

from neuron_sim.io.checkpoint.checkpoint_branch_ownership import (
    check_branch_ownership,
    restore_branch,
    restore_branches,
)
from neuron_sim.io.checkpoint.checkpoint_step_extension import save_state
from neuron_sim.io.checkpoint.state_archive import STATE_FIELDS
from neuron_sim.runtime.step_extension import enable, read_state
from neuron_sim.sim import Sim
from tests.io.checkpoint.test_checkpoint_branch_ownership import XML, _assert_state, _saved, _step
from tests.runtime.test_step_extension_behaviour import ADVANCE
from tests.runtime.test_step_extension_behaviour import implementations as implementations


@pytest.mark.parametrize('count', [1, 7])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_branch_is_independent_of_its_template(tmp_path, count, dtype):
    path = tmp_path / 'snapshot'
    source, initial = _saved(path, count, dtype)
    original = path.read_bytes()
    branch = restore_branch(source, path)
    _assert_state(branch, initial)
    assert branch is not source
    assert branch._model is source._model
    assert branch._recorder is not source._recorder
    check_branch_ownership(source, branch)

    branch.step()
    _assert_state(branch, _step(initial))
    _assert_state(source, initial)

    moved = dict(initial, qpos=initial['qpos'] + 1)
    source.write(qpos=moved['qpos'])
    _assert_state(source, moved)
    _assert_state(branch, _step(initial))
    assert path.read_bytes() == original


def test_branch_from_unrelated_live_state(tmp_path):
    path = tmp_path / 'snapshot'
    _, initial = _saved(path, 2)
    template = Sim(XML, 2)
    sentinel = np.full((2, 1), 19, np.float32)
    template.write(qpos=sentinel)
    before = template.read('qpos', 'qvel', 'time')
    branch = restore_branch(template, path)
    _assert_state(branch, initial)
    after = template.read('qpos', 'qvel', 'time')
    for name, value in before.items():
        np.testing.assert_array_equal(after[name], value, strict=True, err_msg=name)


@pytest.mark.simulator
def test_simulator_branch(tmp_path):
    path = tmp_path / 'snapshot'
    _, initial = _saved(path, 1)
    template = Sim(XML, 1, device='sim')
    sentinel = np.full((1, 1), 19, np.float32)
    template.write(qpos=sentinel)
    branch = restore_branch(template, path)
    assert branch._device == 'sim'
    branch.step()
    _assert_state(branch, _step(initial))
    np.testing.assert_array_equal(template.read('qpos')['qpos'], sentinel, strict=True)


def test_branch_with_extension_state_in_target_order(tmp_path):
    path = tmp_path / 'extended'
    source, initial = _saved(path, extended=True)
    template = Sim(XML, 2)
    enable(template, ADVANCE)
    branch = restore_branch(template, path, env_ids=[22, 20])
    reordered = {name: value[[2, 0]] for name, value in initial.items()}
    _assert_state(branch, reordered)
    branch.step(2)
    _assert_state(branch, _step(_step(reordered)))
    branch._data.memory.fill(-4)
    _assert_state(source, initial)
    check_branch_ownership(template, branch)


def test_two_single_branches_are_independent(tmp_path):
    path = tmp_path / 'snapshot'
    source, initial = _saved(path, 3)
    first, second = restore_branch(source, path), restore_branch(source, path)
    check_branch_ownership(first, second)
    first.step()
    _assert_state(first, _step(initial))
    _assert_state(second, initial)


def test_single_branch_equals_each_of_a_pair(tmp_path):
    path = tmp_path / 'extended'
    source, _ = _saved(path, extended=True)
    single = restore_branch(source, path, env_ids=[21, 22, 20])
    expected = single.read(*STATE_FIELDS, 'xpos', 'qacc') | read_state(single)
    for branch in restore_branches(source, path, env_ids=[21, 22, 20]):
        actual = branch.read(*STATE_FIELDS, 'xpos', 'qacc') | read_state(branch)
        for name, value in expected.items():
            assert actual[name].tobytes() == value.tobytes(), name


def test_failed_restore_leaves_the_template(tmp_path):
    path = tmp_path / 'incomplete'
    source, initial = _saved(path, extended=True)
    line = path.read_bytes().split(b'\n', 1)[0]
    header = json.loads(line)
    fields = [field for field in header['fields'] if field['name'] != 'memory']
    payload = json.dumps(dict(header, fields=fields)).encode() + b'\n'
    payload += b''.join(initial[field['name']].tobytes() for field in fields)
    path.write_bytes(payload + sha256(payload).digest())
    recorder = source._recorder
    with pytest.raises(ValueError, match='incompatible archive header'):
        restore_branch(source, path, env_ids=[20, 21, 22])
    assert source._recorder is recorder
    _assert_state(source, initial)


def test_empty_batch(tmp_path):
    template = Sim(XML, 0)
    path = tmp_path / 'empty'
    save_state(template, path)
    branch = restore_branch(template, path)
    assert branch._data is not template._data
    assert branch.read('qpos')['qpos'].shape == (0, 1)
