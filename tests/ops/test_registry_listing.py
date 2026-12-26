"""Argument checks of the listing functions and the empty-batch rule of device calls.

``ns.ops.names``, ``ns.ops.list`` and ``ns.ops.find`` refuse a value they cannot use instead of returning an
empty listing. A device call whose batch is empty launches nothing and returns the same empty result on the
simulator and on trainium; the trainium path is replaced by a stand-in, so no toolchain and no device are needed.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.ops import registry
from neuron_sim.ops.operator import STATUSES
from neuron_sim.types import make_data_class

OPERATOR = 'pbd_velocity_recovery'
_State = make_data_class(('x',))
_Bare = make_data_class(())


@pytest.mark.parametrize('status', ['sim', 'simulator ', 'trainium', 'trn', 'cpu', 'Chip', 3])
def test_unknown_status_is_refused(status):
    with pytest.raises(ValueError, match='no status'):
        ops.names(status=status)
    with pytest.raises(ValueError, match='no status'):
        ops.list(status=status)


@pytest.mark.parametrize('status', STATUSES)
def test_known_statuses_are_accepted(status):
    found = ops.names(status=status)
    assert all(ops.get(name).status == status for name in found)
    assert tuple(ops.list(status=status)) == found


@pytest.mark.parametrize('wired', ['yes', 1, 0, 'True'])
def test_wired_must_be_a_bool(wired):
    with pytest.raises(TypeError, match='wired must be None, True or False'):
        ops.names(wired=wired)
    with pytest.raises(TypeError, match='wired must be None, True or False'):
        ops.list(wired=wired)


def test_wired_splits_the_listing():
    every = set(ops.names())
    assert set(ops.names(wired=True)) | set(ops.names(wired=False)) == every
    assert not set(ops.names(wired=True)) & set(ops.names(wired=False))


@pytest.mark.parametrize('text', [None, 3, b'pbd', ['pbd']])
def test_find_takes_a_string(text):
    with pytest.raises(TypeError, match='find takes a string'):
        ops.find(text)


def test_find_ignores_case():
    assert OPERATOR in ops.find('VELOCITY_RECOVERY')


@pytest.mark.parametrize(('result', 'empty'), [
    (np.empty((0, 4, 3)), True),
    (np.empty((5, 0, 3)), True),
    ({'rgb': np.empty((0, 2)), 'valid': np.empty(0, bool)}, True),
    ((np.empty(0), [np.empty((0, 1))]), True),
    (SimpleNamespace(a=np.empty(0), b=np.empty((0, 3))), True),
    (_State(0, np.float32, x=np.empty((0, 3), np.float32)), True),
    (_State(2, np.float32, x=np.empty((2, 0), np.float32)), True),
    ((_State(0, np.float32, x=np.empty((0, 3), np.float32)), np.empty(0)), True),
    (_Bare(0, np.float32), True),
    (np.zeros((1, 3)), False),
    (_State(1, np.float32, x=np.zeros((1, 3), np.float32)), False),
    (_Bare(2, np.float32), False),
    ({'rgb': np.empty((0, 2)), 'valid': np.zeros(1)}, False),
    ((np.empty(0), 1.0), False),
    ({}, False),
    ((), False),
    (None, False),
    (0.0, False),
])
def test_empty_result(result, empty):
    assert registry._empty(result) is empty


def _entry(monkeypatch, function):
    """Make ``OPERATOR``'s device entry ``function`` without importing its kernel role."""
    assert ops.get(OPERATOR).invocation == 'entry'
    real = registry._attribute

    def attribute(name, role, attribute):
        if role == 'kernel':
            return function
        return real(name, role, attribute)

    monkeypatch.setattr(registry, '_attribute', attribute)


def _arguments(nenv, particles=4):
    position = np.zeros((nenv, particles, 3), np.float32)
    return (np.float32(0.01), position, position.copy(), np.ones((nenv, particles), np.float32),
            np.ones((nenv, particles), bool))


@pytest.mark.parametrize(('nenv', 'particles'), [(0, 4), (3, 0)])
def test_empty_batch_is_the_same_on_both_devices(monkeypatch, nenv, particles):
    def recovery(timestep, original_position, projected_position, inv_mass, valid):
        return np.empty_like(original_position)

    _entry(monkeypatch, recovery)
    arguments = _arguments(nenv, particles)
    simulated = ops.run(OPERATOR, *arguments, device='simulator')
    chip = ops.run(OPERATOR, *arguments, device='trainium')
    assert simulated.shape == chip.shape == (nenv, particles, 3)
    assert simulated.dtype == chip.dtype
    entry = ops.device_entry(OPERATOR, device='trainium')
    assert entry(*arguments).shape == (nenv, particles, 3)


def test_an_empty_state_batch_is_the_same_on_both_devices(monkeypatch):
    """An entry that returns a batched state with no environment (as ``Kernel.simulate`` does) launches nothing."""
    def recovery(timestep, original_position, projected_position, inv_mass, valid):
        return _State(0, np.float32, x=np.empty((0, 3), np.float32))

    _entry(monkeypatch, recovery)
    arguments = _arguments(0)
    simulated = ops.run(OPERATOR, *arguments, device='simulator')
    chip = ops.run(OPERATOR, *arguments, device='trainium')
    assert simulated.nenv == chip.nenv == 0
    assert simulated.x.shape == chip.x.shape == (0, 3)


def test_a_state_result_without_a_launch_is_still_refused_on_trainium(monkeypatch):
    def recovery(timestep, original_position, projected_position, inv_mass, valid):
        return _State(2, np.float32, x=np.zeros((2, 3), np.float32))

    _entry(monkeypatch, recovery)
    with pytest.raises(registry.DeviceUnavailable, match='no kernel launch reached the device'):
        ops.run(OPERATOR, *_arguments(2), device='trainium')


def test_a_result_without_a_launch_is_still_refused_on_trainium(monkeypatch):
    def recovery(timestep, original_position, projected_position, inv_mass, valid):
        return np.zeros_like(original_position)

    _entry(monkeypatch, recovery)
    arguments = _arguments(2)
    assert ops.run(OPERATOR, *arguments, device='simulator').shape == (2, 4, 3)
    with pytest.raises(registry.DeviceUnavailable, match='no kernel launch reached the device'):
        ops.run(OPERATOR, *arguments, device='trainium')
