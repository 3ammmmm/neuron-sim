"""The package errors that the speed settings raise when ``run_plan`` refuses them.

``envs_per_partition`` above 1 meets ``sim.forward()`` before anything is built, so that test needs no kernel. A
refusal of the fused step is wrapped: a ValueError (such as a step that does not fit SBUF) becomes a
``SettingError``, anything else an ``UnsupportedSettingError``, and the original is the ``__cause__``. Those
tests replace ``launcher._step_route`` so no kernel is built, but the launcher looks up the refusal classes in
the simulator adapter, which needs the NKI toolchain.
"""

from unittest.mock import Mock

import mujoco
import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim.errors import Error, InvalidArgumentError, SettingError, UnsupportedSettingError
from neuron_sim.runtime import launcher, loader, plan

XML = '''<mujoco>
    <option iterations="3" ls_iterations="3" tolerance="0"><flag island="disable"/></option>
    <worldbody><body><joint type="slide" limited="true" range="-.1 .1"/>
    <geom size=".1"/></body></worldbody></mujoco>'''


def _model():
    """A limited slider past its limit: one constraint row, float32, one environment."""
    source = mujoco.MjModel.from_xml_string(XML)
    frame = mujoco.MjData(source)
    frame.qpos[0] = .2
    mujoco.mj_forward(source, frame)
    model = loader.put_model(source).cast(np.float32)
    return model, loader.put_data(source, [frame], model, np.float32)


@pytest.fixture
def dispatch(monkeypatch):
    """Record every launch instead of running it."""
    def answer(model, data, segment, device):
        name = getattr(segment, 'name', segment)
        return data, dict(segment=name, device=device, execution='simulator', kernel=None)

    mock = Mock(side_effect=answer)
    monkeypatch.setattr(launcher, '_dispatch', mock)
    monkeypatch.setattr(launcher, '_prepare_group', Mock())
    return mock


def _refuse(error):
    def route(*args, **kwargs):
        raise error

    return route


# Before any launch


def test_packed_forward_is_unsupported_before_any_launch(dispatch, monkeypatch):
    model, data = _model()
    route = Mock()
    monkeypatch.setattr(launcher, '_step_route', route)
    with ns.envs_per_partition(2):
        with pytest.raises(UnsupportedSettingError, match=r'a forward \(nstep=0\)') as info:
            launcher.run_plan(model, data, device='sim', nstep=0)
    assert str(info.value) == ('envs_per_partition > 1 runs whole steps of a physics-only simulation; '
                               'a forward (nstep=0), topic extensions and renders need 1')
    assert isinstance(info.value, Error) and isinstance(info.value, NotImplementedError)
    assert not isinstance(info.value, ValueError)
    assert info.value.__cause__ is None
    dispatch.assert_not_called()
    route.assert_not_called()
    assert launcher.last_run() is None and launcher.last_record() is None


def test_one_per_partition_forward_is_not_refused(dispatch):
    model, data = _model()
    with ns.envs_per_partition(1):
        launcher.run_plan(model, data, device='sim', nstep=0)
    assert dispatch.called
    assert 'settings_ignored' not in launcher.last_run()


# The message of a wrapped refusal


@pytest.mark.parametrize('count,group,expected', [
    (2, 1, 'substeps=2'),
    (1, 4, 'envs_per_partition=4'),
    (3, 2, 'substeps=3 and envs_per_partition=2'),
])
def test_refusal_names_the_settings(count, group, expected):
    original = ValueError('300000 bytes/partition')
    error = launcher._setting_refusal(original, count, group)
    assert type(error) is SettingError
    assert str(error) == f'{expected}: the fused step cannot run this model: 300000 bytes/partition'


def test_refusal_class_follows_the_original():
    assert type(launcher._setting_refusal(ValueError('x'), 2, 1)) is SettingError
    assert type(launcher._setting_refusal(plan.UnsupportedPlanError('x'), 2, 1)) is UnsupportedSettingError
    assert type(launcher._setting_refusal(NotImplementedError('x'), 1, 2)) is UnsupportedSettingError
    assert type(launcher._setting_refusal(RuntimeError('x'), 1, 2)) is UnsupportedSettingError


# Refusals of the fused step through run_plan


@pytest.mark.simulator
def test_capacity_refusal_with_substeps_keeps_its_cause(dispatch, monkeypatch):
    from neuron_sim.runtime import conv as _conv

    model, data = _model()
    refusal = _conv.CapacityError('300000 bytes/partition')
    monkeypatch.setattr(launcher, '_step_route', _refuse(refusal))
    with ns.substeps(2), pytest.raises(SettingError) as info:
        launcher.run_plan(model, data, device='sim', nstep=4)
    assert info.value.__cause__ is refusal
    assert str(info.value) == 'substeps=2: the fused step cannot run this model: 300000 bytes/partition'
    assert isinstance(info.value, InvalidArgumentError) and isinstance(info.value, ValueError)
    assert not isinstance(info.value, _conv.CapacityError)
    dispatch.assert_not_called()
    assert launcher.last_run() is None


@pytest.mark.simulator
def test_capacity_refusal_with_envs_per_partition_keeps_its_cause(dispatch, monkeypatch):
    from neuron_sim.runtime import conv as _conv

    model, data = _model()
    refusal = _conv.CapacityError('envs_per_partition=8 does not fit SBUF')
    monkeypatch.setattr(launcher, '_step_route', _refuse(refusal))
    with ns.substeps(2), ns.envs_per_partition(8), pytest.raises(SettingError) as info:
        launcher.run_plan(model, data, device='sim', nstep=2)
    assert info.value.__cause__ is refusal
    assert str(info.value) == ('substeps=2 and envs_per_partition=8: the fused step cannot run this model: '
                               'envs_per_partition=8 does not fit SBUF')
    dispatch.assert_not_called()


@pytest.mark.simulator
def test_unsupported_refusal_with_substeps_keeps_its_cause(dispatch, monkeypatch):
    model, data = _model()
    refusal = plan.UnsupportedPlanError('step contains an unsupported segment or extension')
    monkeypatch.setattr(launcher, '_step_route', _refuse(refusal))
    with ns.substeps(2), pytest.raises(UnsupportedSettingError) as info:
        launcher.run_plan(model, data, device='sim', nstep=2)
    assert info.value.__cause__ is refusal
    assert isinstance(info.value, NotImplementedError) and not isinstance(info.value, ValueError)
    assert str(info.value) == f'substeps=2: the fused step cannot run this model: {refusal}'
    dispatch.assert_not_called()


@pytest.mark.simulator
def test_dropped_switch_is_not_an_error(dispatch, monkeypatch):
    """Without substeps or envs_per_partition the refusal only drops the switch."""
    from neuron_sim.runtime import conv as _conv

    model, data = _model()
    refusal = _conv.CapacityError('300000 bytes/partition')
    monkeypatch.setattr(launcher, '_step_route', _refuse(refusal))
    with ns.balance_engines():
        launcher.run_plan(model, data, device='sim', nstep=2)
    assert launcher.last_run()['settings_ignored'] == f'the fused step cannot run this model: {refusal}'
    assert dispatch.called
