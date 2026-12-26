"""The fused step settings: envs_per_partition, convergence_exit, balance_engines, dense_inertia and
matrix_engine_hessian, and the package errors that the settings, shards and substeps raise for wrong values.

The context managers are plain Python. The routing tests replace ``launcher._dispatch`` and
``launcher._prepare_group`` so nothing runs, but the ones that reach the step route build the fused step
and therefore need the simulator toolchain.
"""

from contextlib import ExitStack
from contextvars import Context, copy_context
from dataclasses import FrozenInstanceError, replace
from types import SimpleNamespace
from unittest.mock import Mock

import mujoco
import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim.errors import InvalidTypeError, SettingError, UnsupportedSettingError
from neuron_sim.runtime import device as _device, launcher, loader, plan
from neuron_sim.types import SolverType
from tests.runtime.fused.test_fused_constraint_solve import _limited

SWITCHES = {'convergence_exit': launcher.convergence_exit, 'balance_engines': launcher.balance_engines,
            'dense_inertia': launcher.dense_inertia, 'matrix_engine_hessian': launcher.matrix_engine_hessian}
NEW_SWITCHES = ('dense_inertia', 'matrix_engine_hessian')
EXIT_REASON = launcher.EXIT_REASON
ELLIPTIC_REASON = ('matrix_engine_hessian does not apply (the model has elliptic cones); the Hessian stays on the '
                   'Vector engine')
EXECUTION = {'reference': 'reference', 'sim': 'simulator', 'trn': 'chip'}
BASE_KEYS = {'segment', 'device', 'execution', 'kernel', 'nstep', 'steps'}


def _answer(model, data, segment, device):
    name = getattr(segment, 'name', segment)
    return data, dict(segment=name, device=device, execution=EXECUTION[device], launches=[])


@pytest.fixture
def mocked(monkeypatch):
    """Record every launch and every device preparation instead of running them."""
    dispatch = Mock(side_effect=_answer)
    prepare = Mock()
    monkeypatch.setattr(launcher, '_dispatch', dispatch)
    monkeypatch.setattr(launcher, '_prepare_group', prepare)
    return SimpleNamespace(dispatch=dispatch, prepare=prepare)


def _packed(nenv=1, count=2):
    """A stand-in for trainium state placed with ``count`` environments per partition."""
    return SimpleNamespace(nenv=nenv, dtype=np.dtype(np.float32), envs_per_partition=count)


def _tolerant():
    """The limited slider with a positive tolerance, so the Newton solve can stop early."""
    model, data = _limited()
    return replace(model, opt=replace(model.opt, tolerance=1e-6)), data


def _conjugate():
    """The limited slider solved with conjugate gradient."""
    model, data = _limited()
    return replace(model, opt=replace(model.opt, solver=SolverType.CG)), data


def _elliptic():
    """A sphere resting on a plane with elliptic friction cones, islands off: one live contact with cone rows."""
    source = mujoco.MjModel.from_xml_string('''<mujoco>
        <option iterations="3" ls_iterations="3" tolerance="0" cone="elliptic"><flag island="disable"/></option>
        <worldbody><geom type="plane" size="1 1 .1"/>
        <body pos="0 0 .099"><freejoint/><geom size=".1"/></body></worldbody></mujoco>''')
    frame = mujoco.MjData(source)
    mujoco.mj_forward(source, frame)
    assert frame.ncon > 0
    model = loader.put_model(source).cast(np.float32)
    return model, loader.put_data(source, [frame], model, np.float32)


def _free():
    """An unlimited slider solved with Newton, islands off: no contacts, limits, equality or friction loss."""
    source = mujoco.MjModel.from_xml_string('''<mujoco>
        <option iterations="3" ls_iterations="3" tolerance="0"><flag island="disable"/></option>
        <worldbody><body><joint type="slide"/><geom size=".1"/></body></worldbody></mujoco>''')
    frame = mujoco.MjData(source)
    mujoco.mj_forward(source, frame)
    model = loader.put_model(source).cast(np.float32)
    return model, loader.put_data(source, [frame], model, np.float32)


def _same(calls, expected):
    """Compare recorded ``(model, data, name)`` calls by identity; models and data have no plain equality."""
    actual = [(item.args[0], item.args[1], getattr(item.args[2], 'name', item.args[2])) for item in calls]
    assert len(actual) == len(expected)
    for (model, data, name), (want_model, want_data, want_name) in zip(actual, expected, strict=True):
        assert model is want_model and data is want_data and name == want_name


def _launcher_keys(model):
    return {key for key in model._tables if isinstance(key, tuple) and key[:1] == (launcher.__name__,)}


def _device_build_keys(model):
    return {key for key in model._tables if isinstance(key, tuple) and key[:2] == (_device.__name__, 'fused_step')
            and 'build' in key}


def _settings_in_keys(model):
    return any(isinstance(item, launcher.StepSettings) for key in model._tables if isinstance(key, tuple)
               for item in key)


# Context managers


def test_defaults():
    settings = launcher.step_settings()
    assert settings == launcher.StepSettings() == launcher.StepSettings(1, False, False)
    assert settings == launcher.StepSettings(1, False, False, False, False)
    assert settings.is_default()
    assert settings.build_options() == dict(convergence_exit=False, balance_engines=False, dense_inertia=False,
                                            matrix_engine_hessian=False)


def test_top_level_exports():
    """Every setting is reachable as ns.<name>, the same function as in the launcher."""
    for name in ('envs_per_partition', *SWITCHES):
        assert getattr(ns, name) is getattr(launcher, name)
    assert ns.dense_inertia is launcher.dense_inertia
    assert ns.matrix_engine_hessian is launcher.matrix_engine_hessian


@pytest.mark.parametrize('value', [0, -1, True, False, 1.0, 2.0, '2', None, np.bool_(True)])
def test_envs_per_partition_rejects(value):
    with pytest.raises(SettingError, match='envs_per_partition must be a positive integer') as info:
        with launcher.envs_per_partition(value):
            pass
    assert isinstance(info.value, ValueError)
    assert launcher.step_settings().is_default()


@pytest.mark.parametrize('name', sorted(SWITCHES))
@pytest.mark.parametrize('value', [0, 1, None, 'yes', np.bool_(True)])
def test_switch_rejects(name, value):
    with pytest.raises(InvalidTypeError, match=f'{name} takes a boolean') as info:
        with SWITCHES[name](value):
            pass
    assert isinstance(info.value, TypeError)
    assert launcher.step_settings().is_default()


@pytest.mark.parametrize('value', [0, -1, True, 1.0, '2'])
def test_shards_rejects(value):
    with pytest.raises(SettingError, match='cores must be a positive integer or None') as info:
        with ns.shards(value):
            pass
    assert isinstance(info.value, ValueError)


@pytest.mark.parametrize('value', [0, -1, True, 2.0, '2', None])
def test_substeps_rejects_count(value):
    with pytest.raises(SettingError, match='K must be a positive integer') as info:
        with ns.substeps(value):
            pass
    assert isinstance(info.value, ValueError)
    assert plan.SUBSTEPS.get() == (1, False)


@pytest.mark.parametrize('value', [0, 1, None, 'yes'])
def test_substeps_rejects_unroll(value):
    with pytest.raises(InvalidTypeError, match='unroll must be a boolean') as info:
        with ns.substeps(2, unroll=value):
            pass
    assert isinstance(info.value, TypeError)
    assert plan.SUBSTEPS.get() == (1, False)


@pytest.mark.parametrize('value', [2, np.int64(3), np.uint8(8)])
def test_envs_per_partition_accepts_integers(value):
    with launcher.envs_per_partition(value):
        count = launcher.step_settings().envs_per_partition
        assert count == int(value) and type(count) is int
    assert launcher.step_settings().envs_per_partition == 1


@pytest.mark.parametrize('name', sorted(SWITCHES))
def test_switch_values(name):
    with SWITCHES[name]():
        assert getattr(launcher.step_settings(), name) is True
        with SWITCHES[name](False):
            assert getattr(launcher.step_settings(), name) is False
            assert launcher.step_settings().is_default()
        assert getattr(launcher.step_settings(), name) is True
    assert getattr(launcher.step_settings(), name) is False


def test_rejected_value_keeps_current_setting():
    with launcher.envs_per_partition(2), launcher.convergence_exit(), launcher.balance_engines():
        expected = launcher.step_settings()
        with pytest.raises(SettingError):
            with launcher.envs_per_partition(0):
                pass
        for switch in SWITCHES.values():
            with pytest.raises(InvalidTypeError):
                with switch(1):
                    pass
        assert launcher.step_settings() == expected == launcher.StepSettings(2, True, True)


def test_nesting():
    with launcher.envs_per_partition(2):
        outer = launcher.step_settings()
        with launcher.envs_per_partition(4), launcher.balance_engines():
            assert launcher.step_settings() == launcher.StepSettings(4, False, True)
            with launcher.convergence_exit():
                assert launcher.step_settings() == launcher.StepSettings(4, True, True)
            assert launcher.step_settings() == launcher.StepSettings(4, False, True)
        assert launcher.step_settings() == outer == launcher.StepSettings(envs_per_partition=2)
    assert launcher.step_settings().is_default()
    assert outer.envs_per_partition == 2


def test_reset_after_exception():
    with pytest.raises(RuntimeError):
        with launcher.envs_per_partition(3):
            with launcher.convergence_exit(), launcher.balance_engines():
                raise RuntimeError
    assert launcher.step_settings().is_default()
    with launcher.envs_per_partition(2):
        with pytest.raises(KeyError):
            with launcher.envs_per_partition(5), launcher.convergence_exit():
                raise KeyError
        assert launcher.step_settings() == launcher.StepSettings(envs_per_partition=2)


def test_context_isolation():
    def enter():
        with launcher.envs_per_partition(6), launcher.convergence_exit(), launcher.balance_engines():
            return launcher.step_settings()

    assert Context().run(enter) == launcher.StepSettings(6, True, True)
    assert launcher.step_settings().is_default()
    with launcher.envs_per_partition(2), launcher.balance_engines():
        inside = launcher.StepSettings(2, False, True)
        assert copy_context().run(launcher.step_settings) == inside
        assert Context().run(launcher.step_settings).is_default()
        assert Context().run(enter) == launcher.StepSettings(6, True, True)
        assert launcher.step_settings() == inside


# StepSettings


def test_step_settings_value():
    settings = launcher.StepSettings(envs_per_partition=4, convergence_exit=True)
    with pytest.raises(FrozenInstanceError):
        settings.envs_per_partition = 2
    assert hash(settings) == hash(launcher.StepSettings(4, True, False))
    assert hash(settings) == hash(launcher.StepSettings(4, True, False, False, False))
    assert settings.build_options() == dict(convergence_exit=True, balance_engines=False, dense_inertia=False,
                                            matrix_engine_hessian=False)
    assert 'envs_per_partition' not in settings.build_options()
    assert launcher.StepSettings(balance_engines=True).build_options() == dict(
        convergence_exit=False, balance_engines=True, dense_inertia=False, matrix_engine_hessian=False)
    assert launcher.StepSettings(dense_inertia=True).build_options() == dict(
        convergence_exit=False, balance_engines=False, dense_inertia=True, matrix_engine_hessian=False)
    assert launcher.StepSettings(matrix_engine_hessian=True).build_options() == dict(
        convergence_exit=False, balance_engines=False, dense_inertia=False, matrix_engine_hessian=True)


@pytest.mark.parametrize('settings', [launcher.StepSettings(envs_per_partition=2),
                                      launcher.StepSettings(convergence_exit=True),
                                      launcher.StepSettings(balance_engines=True),
                                      launcher.StepSettings(dense_inertia=True),
                                      launcher.StepSettings(matrix_engine_hessian=True)])
def test_any_setting_is_special(settings):
    assert not settings.is_default()
    assert replace(settings, envs_per_partition=1, convergence_exit=False, balance_engines=False,
                   dense_inertia=False, matrix_engine_hessian=False).is_default()


def test_snapshot_is_detached():
    with launcher.envs_per_partition(2), launcher.convergence_exit():
        snapshot = launcher.step_settings()
    assert snapshot == launcher.StepSettings(2, True, False)
    assert launcher.step_settings() != snapshot


# Routing without a kernel build


def test_reference_ignores_settings(mocked):
    model, data = _limited()
    launcher.run_plan(model, data, device='reference', nstep=2)
    names = [item.args[2] for item in mocked.dispatch.call_args_list]
    assert names and 'fused_step' not in names
    mocked.dispatch.reset_mock()
    with launcher.envs_per_partition(2), launcher.convergence_exit(), launcher.balance_engines():
        with launcher.dense_inertia(), launcher.matrix_engine_hessian():
            launcher.run_plan(model, data, device='reference', nstep=2)
    assert [item.args[2] for item in mocked.dispatch.call_args_list] == names
    assert all(item.args[0] is model for item in mocked.dispatch.call_args_list)
    assert set(launcher.last_run()) == BASE_KEYS
    assert {key[1] for key in _launcher_keys(model)} == {'plan'}
    mocked.prepare.assert_not_called()


def test_trn_refuses_a_different_count(mocked):
    """Placed state names the count it keeps; host Data says the count is set when the state is placed."""
    model, data = _limited()
    with launcher.envs_per_partition(3):
        with pytest.raises(SettingError, match='keeps 2 environments per partition'):
            launcher.run_plan(model, _packed(), device='trn')
        with pytest.raises(SettingError, match='keeps 1 environment per partition') as single:
            launcher.run_plan(model, _packed(count=1), device='trn')
        assert 'environments' not in str(single.value)
        with pytest.raises(SettingError) as host:
            launcher.run_plan(model, data, device='trn')
    assert isinstance(single.value, ValueError) and isinstance(host.value, ValueError)
    assert str(host.value) == ('envs_per_partition=3 needs state placed on trainium with that setting; set it when '
                               'the Sim is created')
    assert launcher.last_run() is None
    mocked.dispatch.assert_not_called()
    mocked.prepare.assert_not_called()


@pytest.mark.parametrize('count', [1, 2])
def test_trn_packed_forward_refused(mocked, count):
    model, _ = _limited()
    with launcher.envs_per_partition(count):
        with pytest.raises(UnsupportedSettingError, match=r'a forward \(nstep=0\)') as info:
            launcher.run_plan(model, _packed(), device='trn', nstep=0)
    assert isinstance(info.value, NotImplementedError)
    assert launcher.last_run() is None
    mocked.dispatch.assert_not_called()
    mocked.prepare.assert_not_called()


def _dispatched(mocked):
    return [getattr(item.args[2], 'name', item.args[2]) for item in mocked.dispatch.call_args_list]


@pytest.mark.parametrize('device', ['sim', 'trn'])
def test_switches_dropped_for_forward(mocked, device):
    model, data = _tolerant()
    launcher.run_plan(model, data, device=device, nstep=0)
    plain = _dispatched(mocked)
    mocked.dispatch.reset_mock()
    with launcher.convergence_exit(), launcher.balance_engines():
        with launcher.dense_inertia(), launcher.matrix_engine_hessian():
            launcher.run_plan(model, data, device=device, nstep=0)
    assert _dispatched(mocked) == plain and 'fused_step' not in plain
    assert launcher.last_run()['settings_ignored'] == 'sim.forward() does not run the fused step'
    assert not {'envs_per_partition', 'convergence_exit', 'balance_engines', *NEW_SWITCHES} & set(launcher.last_run())
    assert {key[1] for key in _launcher_keys(model)} == {'plan'}
    mocked.prepare.assert_not_called()


def test_simulator_packed_forward_refused(mocked):
    model, data = _limited()
    with launcher.envs_per_partition(2):
        with pytest.raises(UnsupportedSettingError, match=r'a forward \(nstep=0\)') as info:
            launcher.run_plan(model, data, device='sim', nstep=0)
    assert isinstance(info.value, NotImplementedError) and not isinstance(info.value, ValueError)
    assert launcher.last_run() is None
    mocked.dispatch.assert_not_called()


class _Declaring:
    """The plan module as the launcher sees it, with one render chain declared on every model."""

    def declarations(self, model):
        return ('render',)

    def __getattr__(self, name):
        return getattr(plan, name)


def test_switches_dropped_with_declarations(mocked, monkeypatch):
    model, data = _tolerant()
    monkeypatch.setattr(launcher, 'plan', _Declaring())
    monkeypatch.setattr(launcher, 'bind_batch', lambda m, d: d)
    with launcher.convergence_exit(), launcher.balance_engines():
        with launcher.dense_inertia(), launcher.matrix_engine_hessian():
            launcher.run_plan(model, data, device='sim', nstep=2)
    assert 'fused_step' not in _dispatched(mocked)
    assert not set(NEW_SWITCHES) & set(launcher.last_run())
    assert launcher.last_run()['settings_ignored'] == ('topic extensions and renders do not run in the '
                                                       'fused step')
    with launcher.envs_per_partition(2):
        with pytest.raises(UnsupportedSettingError, match='topic extensions and renders need 1'):
            launcher.run_plan(model, data, device='sim', nstep=2)


def test_exit_applies():
    model, _ = _limited()
    schedule = plan.build_plan(model)
    assert not launcher._exit_applies(model, schedule)
    tolerant, _ = _tolerant()
    assert launcher._exit_applies(tolerant, plan.build_plan(tolerant))
    single = replace(tolerant, opt=replace(tolerant.opt, iterations=1))
    assert not launcher._exit_applies(single, plan.build_plan(single))
    cg = SimpleNamespace(opt=tolerant.opt, steps=[plan.Step('segment', 'solve_cg', 'acceleration', 'constraints')])
    assert not launcher._exit_applies(cg, cg)
    islands = SimpleNamespace(steps=[plan.Step('segment', 'newton_islands', 'acceleration', 'constraints')])
    assert not launcher._exit_applies(tolerant, islands)


def test_newton_applies():
    model, _ = _limited()
    assert launcher._newton_applies(plan.build_plan(model))
    conjugate, _ = _conjugate()
    assert not launcher._newton_applies(plan.build_plan(conjugate))
    for name in ('solve_cg', 'newton_islands'):
        assert not launcher._newton_applies(SimpleNamespace(steps=[plan.Step('segment', name, 'acceleration',
                                                                             'constraints')]))


@pytest.mark.parametrize('device', ['sim', 'trn'])
@pytest.mark.parametrize('switches', [('dense_inertia',), ('matrix_engine_hessian',), NEW_SWITCHES])
def test_dense_switches_dropped_without_newton(mocked, device, switches):
    """Conjugate gradient drops both switches together and keeps the default route."""
    model, data = _conjugate()
    launcher.run_plan(model, data, device=device, nstep=2)
    plain = _dispatched(mocked)
    mocked.dispatch.reset_mock()
    with ExitStack() as stack:
        for name in switches:
            stack.enter_context(SWITCHES[name]())
        launcher.run_plan(model, data, device=device, nstep=2)
    assert _dispatched(mocked) == plain and 'fused_step' not in plain
    route = launcher.last_run()
    assert route['settings_ignored'] == launcher.DENSE_REASON
    assert route['settings_ignored'] == ('dense_inertia and matrix_engine_hessian need the Newton solver without '
                                         'islands')
    assert not {'path', *NEW_SWITCHES} & set(route)
    assert {key[1] for key in _launcher_keys(model)} == {'plan'}
    mocked.prepare.assert_not_called()


@pytest.mark.parametrize('device', ['sim', 'trn'])
@pytest.mark.parametrize('switches', [('dense_inertia',), ('matrix_engine_hessian',), NEW_SWITCHES])
def test_dense_switches_dropped_without_constraints(mocked, device, switches):
    """A Newton model with no constraints has no solve: both switches are dropped, and the reason says so."""
    model, data = _free()
    schedule = plan.build_plan(model)
    assert not launcher._newton_applies(schedule)
    assert any(step.kind == 'zero' and step.name == 'qfrc_constraint' for step in schedule.steps)
    launcher.run_plan(model, data, device=device, nstep=2)
    plain = _dispatched(mocked)
    mocked.dispatch.reset_mock()
    with ExitStack() as stack:
        for name in switches:
            stack.enter_context(SWITCHES[name]())
        launcher.run_plan(model, data, device=device, nstep=2)
    assert _dispatched(mocked) == plain and 'fused_step' not in plain
    route = launcher.last_run()
    assert route['settings_ignored'] == launcher.NO_ROWS_REASON
    assert route['settings_ignored'] == ('dense_inertia and matrix_engine_hessian do not apply: the model has no '
                                         'constraints, so there is no Newton solve')
    assert not {'path', *NEW_SWITCHES} & set(route)
    mocked.prepare.assert_not_called()


@pytest.mark.parametrize('device', ['sim', 'trn'])
def test_dropped_reasons_are_joined(mocked, device):
    """Every switch dropped for its own reason is reported, in order, in one message."""
    model, data = _conjugate()
    with launcher.convergence_exit(), launcher.dense_inertia():
        launcher.run_plan(model, data, device=device, nstep=2)
    assert launcher.last_run()['settings_ignored'] == f'{EXIT_REASON}; {launcher.DENSE_REASON}'
    with launcher.convergence_exit():
        launcher.run_plan(model, data, device=device, nstep=2)
    assert launcher.last_run()['settings_ignored'] == EXIT_REASON
    assert EXIT_REASON == 'convergence_exit needs the Newton solver without islands, tolerance > 0 and iterations > 1'
    mocked.prepare.assert_not_called()


@pytest.mark.parametrize('device', ['sim', 'trn'])
def test_convergence_exit_dropped_without_constraints(mocked, device):
    """A model with no constraints has no Newton solve to stop early: the reason says so, not the solver options."""
    model, data = _free()
    model = replace(model, opt=replace(model.opt, tolerance=1e-6))
    schedule = plan.build_plan(model)
    assert launcher._no_rows(schedule) and not launcher._exit_applies(model, schedule)
    launcher.run_plan(model, data, device=device, nstep=2)
    plain = _dispatched(mocked)
    mocked.dispatch.reset_mock()
    with launcher.convergence_exit():
        launcher.run_plan(model, data, device=device, nstep=2)
    assert _dispatched(mocked) == plain and 'fused_step' not in plain
    route = launcher.last_run()
    assert route['settings_ignored'] == launcher.EXIT_NO_ROWS_REASON
    assert route['settings_ignored'] == ('convergence_exit does not apply: the model has no constraints, so there is '
                                         'no Newton solve')
    assert not {'path', 'convergence_exit'} & set(route)
    mocked.dispatch.reset_mock()
    with launcher.convergence_exit(), launcher.dense_inertia():
        launcher.run_plan(model, data, device=device, nstep=2)
    assert _dispatched(mocked) == plain
    assert launcher.last_run()['settings_ignored'] == f'{launcher.EXIT_NO_ROWS_REASON}; {launcher.NO_ROWS_REASON}'
    assert {key[1] for key in _launcher_keys(model)} == {'plan'}
    mocked.prepare.assert_not_called()


def test_no_rows():
    """Only a step that zeroes the constraint force instead of solving counts as having no constraints."""
    model, _ = _limited()
    assert not launcher._no_rows(plan.build_plan(model))
    free, _ = _free()
    assert launcher._no_rows(plan.build_plan(free))
    zero = SimpleNamespace(steps=[plan.Step('zero', 'qfrc_constraint', 'acceleration', 'constraints')])
    assert launcher._no_rows(zero)
    assert launcher._exit_reason(zero) == launcher.EXIT_NO_ROWS_REASON
    assert launcher._dense_reason(zero) == launcher.NO_ROWS_REASON
    solve = SimpleNamespace(steps=[plan.Step('segment', 'solve_cg', 'acceleration', 'constraints')])
    assert not launcher._no_rows(solve)
    assert launcher._exit_reason(solve) == launcher.EXIT_REASON
    assert launcher._dense_reason(solve) == launcher.DENSE_REASON


# Routing with a kernel build


@pytest.mark.simulator
@pytest.mark.parametrize('device', ['sim', 'trn'])
def test_convergence_exit_without_effect_keeps_default_route(mocked, device):
    model, data = _limited()
    launcher.run_plan(model, data, device=device, nstep=2)
    plain = _dispatched(mocked)
    mocked.dispatch.reset_mock()
    with launcher.convergence_exit():
        launcher.run_plan(model, data, device=device, nstep=2)
    assert _dispatched(mocked) == plain and 'fused_step' not in plain
    assert launcher.last_run()['settings_ignored'].startswith('convergence_exit needs the Newton solver')
    assert 'convergence_exit' not in launcher.last_run()
    assert {key[1] for key in _launcher_keys(model)} == {'plan'}
    assert not _device_build_keys(model)
    mocked.prepare.assert_not_called()


@pytest.mark.simulator
@pytest.mark.parametrize('device', ['sim', 'trn'])
def test_convergence_exit_dropped_keeps_other_switch(mocked, device):
    model, data = _limited()
    with launcher.convergence_exit(), launcher.balance_engines():
        launcher.run_plan(model, data, device=device, nstep=2)
    route = launcher.last_run()
    assert (route['path'], route['convergence_exit'], route['balance_engines']) == ('step', False, True)
    assert route['settings_ignored'].startswith('convergence_exit needs the Newton solver')
    assert (launcher.__name__, 'substeps', 1, False, launcher.StepSettings(balance_engines=True)) in model._tables


def _refuse(error):
    def route(*args, **kwargs):
        raise error

    return route


@pytest.mark.simulator
@pytest.mark.parametrize('device', ['sim', 'trn'])
@pytest.mark.parametrize('error', ['unsupported', 'capacity'])
def test_fused_step_refusal_falls_back(mocked, monkeypatch, device, error):
    from neuron_sim.runtime import conv as _conv

    model, data = _limited()
    launcher.run_plan(model, data, device=device, nstep=2)
    plain = _dispatched(mocked)
    mocked.dispatch.reset_mock()
    refusal = (plan.UnsupportedPlanError('step contains an unsupported segment or extension') if error == 'unsupported'
               else _conv.CapacityError('300000 bytes/partition'))
    monkeypatch.setattr(launcher, '_step_route', _refuse(refusal))
    with launcher.balance_engines():
        launcher.run_plan(model, data, device=device, nstep=2)
    assert _dispatched(mocked) == plain
    route = launcher.last_run()
    assert route['settings_ignored'] == f'the fused step cannot run this model: {refusal}'
    assert 'balance_engines' not in route


@pytest.mark.simulator
def test_fused_step_refusal_raises_where_no_other_route(mocked, monkeypatch):
    model, data = _limited()
    refusal = plan.UnsupportedPlanError('step contains an unsupported segment or extension')
    monkeypatch.setattr(launcher, '_step_route', _refuse(refusal))
    with launcher.envs_per_partition(2), pytest.raises(UnsupportedSettingError) as packed:
        launcher.run_plan(model, data, device='sim', nstep=2)
    with pytest.raises(UnsupportedSettingError) as placed:
        launcher.run_plan(model, _packed(data.nenv, 2), device='trn', nstep=2)
    with plan.substeps(2), launcher.balance_engines(), pytest.raises(UnsupportedSettingError) as grouped:
        launcher.run_plan(model, data, device='sim', nstep=2)
    for info in (packed, placed, grouped):
        assert info.value.__cause__ is refusal
        assert isinstance(info.value, NotImplementedError) and not isinstance(info.value, ValueError)
    assert str(packed.value) == f'envs_per_partition=2: the fused step cannot run this model: {refusal}'
    assert str(placed.value) == str(packed.value)
    assert str(grouped.value) == f'substeps=2: the fused step cannot run this model: {refusal}'
    assert launcher.last_run() is None
    mocked.dispatch.assert_not_called()


@pytest.mark.simulator
@pytest.mark.parametrize('device', ['sim', 'trn'])
def test_default_single_step_route(mocked, device):
    from neuron_sim.runtime import conv as _conv

    model, data = _limited()
    for _ in range(2):
        launcher.run_plan(model, data, device=device)
        assert set(launcher.last_run()) == BASE_KEYS
    assert {key[1] for key in _launcher_keys(model)} == {'plan'}
    assert all(item.args[0] is model for item in mocked.dispatch.call_args_list)
    assert 'fused_step' not in [getattr(item.args[2], 'name', item.args[2]) for item in mocked.dispatch.call_args_list]
    assert (_conv.__name__, 'fused_step', 1) not in model._tables
    assert not _device_build_keys(model)
    mocked.prepare.assert_not_called()


@pytest.mark.simulator
def test_default_fused_trn_route(mocked):
    model, data = _limited()
    with plan.fused():
        for _ in range(2):
            launcher.run_plan(model, data, device='trn')
            assert launcher.last_run()['path'] == 'step'
            assert set(launcher.last_run()) == BASE_KEYS | {'path', 'fallback_reason'}
            _same([mocked.dispatch.call_args], [(model, data, 'fused_step')])
    _same(mocked.prepare.call_args_list, [(model, data, 'fused_step')])
    assert {key[1] for key in _launcher_keys(model)} == {'plan', 'fusion'}
    assert not _settings_in_keys(model)


@pytest.mark.simulator
@pytest.mark.parametrize('device', ['sim', 'trn'])
def test_default_substeps_route(mocked, device):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.runtime.fused import fused_step

    model, data = _limited()
    with plan.substeps(2):
        launcher.run_plan(model, data, device=device, nstep=3)
    route = launcher.last_run()
    assert set(route) == BASE_KEYS | {'path', 'fallback_reason', 'substeps', 'unroll'}
    assert {key: route[key] for key in ('execution', 'nstep', 'path', 'fallback_reason', 'substeps', 'unroll')} == dict(
        execution=EXECUTION[device], nstep=3, path='step', fallback_reason=None, substeps=2, unroll=False)
    grouped = model._tables[(launcher.__name__, 'substeps', 2, False)]
    assert grouped is not model
    _same(mocked.dispatch.call_args_list, [(grouped, data, 'fused_step'), (model, data, 'fused_step')])
    assert {key[1] for key in _launcher_keys(model)} == {'plan', 'substeps'}
    assert not _settings_in_keys(model) and not _settings_in_keys(grouped)
    if device == 'trn':
        key = (_device.__name__, 'fused_step', 'build')
        assert _device.build_key('fused_step') == key
        assert grouped._tables[key] is fused_step.build(model, K=2)
        assert model._tables[key] is fused_step.build(model)
        assert _device_build_keys(grouped) == _device_build_keys(model) == {key}
        _same(mocked.prepare.call_args_list, [(grouped, data, 'fused_step'), (model, data, 'fused_step')])
    else:
        key = (_conv.__name__, 'fused_step', 1)
        assert grouped._tables[key] is fused_step.build(model, K=2)
        assert model._tables[key] is fused_step.build(model)
        mocked.prepare.assert_not_called()


# convergence_exit takes this route only when it acts; see test_convergence_exit_reported.
SPECIAL = [
    (launcher.envs_per_partition, (2,), launcher.StepSettings(envs_per_partition=2)),
    (launcher.balance_engines, (), launcher.StepSettings(balance_engines=True)),
]


@pytest.mark.simulator
@pytest.mark.parametrize('device', ['sim', 'trn'])
@pytest.mark.parametrize('setting,arguments,settings', SPECIAL)
def test_special_settings_take_step_route(mocked, device, setting, arguments, settings):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.runtime.fused import fused_step

    model, data = _limited()
    group = settings.envs_per_partition
    if device == 'trn' and group > 1:
        data = _packed(data.nenv, group)
    for _ in range(2):
        with setting(*arguments):
            launcher.run_plan(model, data, device=device, nstep=2)
        assert {key: value for key, value in launcher.last_run().items() if key not in BASE_KEYS} == dict(
            path='step', fallback_reason=None, substeps=1, unroll=False, envs_per_partition=group,
            convergence_exit=False, balance_engines=settings.balance_engines)
    variant = model._tables[(launcher.__name__, 'substeps', 1, False, settings)]
    assert variant is not model
    assert {key[1:] for key in _launcher_keys(model) if key[1] == 'substeps'} == {('substeps', 1, False, settings)}
    _same(mocked.dispatch.call_args_list, [(variant, data, 'fused_step')] * 4)
    kernel = fused_step.build(model, G=group, K=1, **settings.build_options())
    assert kernel.G == group and kernel.convergence_exit is False
    if device == 'trn':
        assert variant._tables[_device.build_key('fused_step', group)] is kernel
        _same(mocked.prepare.call_args_list, [(variant, data, 'fused_step')] * 2)
    else:
        assert variant._tables[(_conv.__name__, 'fused_step', 1)] is kernel
        mocked.prepare.assert_not_called()
    assert (_conv.__name__, 'fused_step', 1) not in model._tables
    assert not _device_build_keys(model)


# The new switches add their route keys only when one of them is asked for, so SPECIAL is unchanged.
DENSE_ROUTES = [
    (('dense_inertia',), launcher.StepSettings(dense_inertia=True), False),
    (('matrix_engine_hessian',), launcher.StepSettings(dense_inertia=True, matrix_engine_hessian=True), True),
    (NEW_SWITCHES, launcher.StepSettings(dense_inertia=True, matrix_engine_hessian=True), True),
]


@pytest.mark.simulator
@pytest.mark.parametrize('device', ['sim', 'trn'])
@pytest.mark.parametrize('switches,settings,matrix', DENSE_ROUTES)
def test_dense_switches_take_step_route(mocked, device, switches, settings, matrix):
    """matrix_engine_hessian brings dense_inertia with it; the route reports both."""
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.runtime.fused import fused_step

    model, data = _limited()
    for _ in range(2):
        with ExitStack() as stack:
            for name in switches:
                stack.enter_context(SWITCHES[name]())
            launcher.run_plan(model, data, device=device, nstep=2)
        assert {key: value for key, value in launcher.last_run().items() if key not in BASE_KEYS} == dict(
            path='step', fallback_reason=None, substeps=1, unroll=False, envs_per_partition=1,
            convergence_exit=False, balance_engines=False, dense_inertia=True, matrix_engine_hessian=matrix)
    variant = model._tables[(launcher.__name__, 'substeps', 1, False, settings)]
    assert variant is not model
    assert {key[1:] for key in _launcher_keys(model) if key[1] == 'substeps'} == {('substeps', 1, False, settings)}
    _same(mocked.dispatch.call_args_list, [(variant, data, 'fused_step')] * 4)
    kernel = fused_step.build(model, **settings.build_options())
    assert (kernel.dense_inertia, kernel.matrix_engine_hessian) == (True, matrix)
    if device == 'trn':
        assert variant._tables[_device.build_key('fused_step', 1)] is kernel
        _same(mocked.prepare.call_args_list, [(variant, data, 'fused_step')] * 2)
    else:
        assert variant._tables[(_conv.__name__, 'fused_step', 1)] is kernel
        mocked.prepare.assert_not_called()
    assert (_conv.__name__, 'fused_step', 1) not in model._tables
    assert not _device_build_keys(model)


@pytest.mark.simulator
@pytest.mark.parametrize('device', ['sim', 'trn'])
@pytest.mark.parametrize('exit_asked', [False, True])
def test_elliptic_cones_keep_dense_inertia(mocked, device, exit_asked):
    """Elliptic cones drop only the matrix Hessian; dense inertia still takes the step route."""
    model, data = _elliptic()
    with ExitStack() as stack:
        if exit_asked:
            stack.enter_context(launcher.convergence_exit())
        stack.enter_context(launcher.matrix_engine_hessian())
        launcher.run_plan(model, data, device=device, nstep=2)
    route = launcher.last_run()
    assert route['path'] == 'step' and route['convergence_exit'] is False
    assert route['dense_inertia'] is True and route['matrix_engine_hessian'] is False
    assert route['settings_ignored'] == (f'{EXIT_REASON}; {ELLIPTIC_REASON}' if exit_asked else ELLIPTIC_REASON)
    assert (launcher.__name__, 'substeps', 1, False, launcher.StepSettings(dense_inertia=True)) in model._tables


@pytest.mark.simulator
def test_trn_packed_state_sets_the_count(mocked):
    from neuron_sim.runtime.fused import fused_step

    model, _ = _limited()
    data = _packed(count=2)
    launcher.run_plan(model, data, device='trn')
    route = launcher.last_run()
    with launcher.envs_per_partition(1):
        launcher.run_plan(model, data, device='trn')
    assert launcher.last_run()['envs_per_partition'] == route['envs_per_partition'] == 2
    assert route['path'] == 'step' and route['substeps'] == 1
    variant = model._tables[(launcher.__name__, 'substeps', 1, False, launcher.StepSettings(envs_per_partition=2))]
    assert variant._tables[_device.build_key('fused_step', 2)] is fused_step.build(model, G=2)
    assert _device.build_key('fused_step', 2) == (_device.__name__, 'fused_step', 'build', 2)
    _same(mocked.prepare.call_args_list, [(variant, data, 'fused_step')] * 2)


@pytest.mark.simulator
@pytest.mark.parametrize('device', ['sim', 'trn'])
def test_convergence_exit_reported(mocked, device):
    model, data = _tolerant()
    with launcher.convergence_exit():
        launcher.run_plan(model, data, device=device)
    assert launcher.last_run()['convergence_exit'] is True
    assert launcher.last_run()['substeps'] == 1
    launcher.run_plan(model, data, device=device)
    assert 'convergence_exit' not in launcher.last_run()
    assert 'settings_ignored' not in launcher.last_run()


@pytest.mark.simulator
@pytest.mark.parametrize('device', ['sim', 'trn'])
def test_tail_uses_single_program_with_same_settings(mocked, device):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.runtime.fused import fused_step

    model, data = _limited()
    if device == 'trn':
        data = _packed(data.nenv, 2)
    settings = launcher.StepSettings(envs_per_partition=2, balance_engines=True)
    with plan.substeps(2), launcher.envs_per_partition(2), launcher.balance_engines():
        launcher.run_plan(model, data, device=device, nstep=3)
    route = launcher.last_run()
    assert (route['substeps'], route['envs_per_partition'], route['balance_engines']) == (2, 2, True)
    grouped = model._tables[(launcher.__name__, 'substeps', 2, False, settings)]
    single = model._tables[(launcher.__name__, 'substeps', 1, False, settings)]
    assert len({id(model), id(grouped), id(single)}) == 3
    _same(mocked.dispatch.call_args_list, [(grouped, data, 'fused_step'), (single, data, 'fused_step')])
    options = settings.build_options()
    if device == 'trn':
        key = _device.build_key('fused_step', 2)
        _same(mocked.prepare.call_args_list, [(grouped, data, 'fused_step'), (single, data, 'fused_step')])
    else:
        key = (_conv.__name__, 'fused_step', 1)
    assert grouped._tables[key] is fused_step.build(model, G=2, K=2, **options)
    assert single._tables[key] is fused_step.build(model, G=2, K=1, **options)
    assert single._tables[key].G == 2


@pytest.mark.simulator
def test_prepare_group_keys(monkeypatch):
    from neuron_sim.runtime.fused import fused_step

    compile_ = Mock(side_effect=lambda kernel: ('compiled', kernel.G))
    monkeypatch.setattr(_device, '_compile', compile_)
    model, data = _limited()
    launcher._prepare_group(model, data, 'fused_step')
    assert model._tables[(_device.__name__, 'fused_step', 'build')] is fused_step.build(model)
    assert model._tables[(_device.__name__, 'fused_step', data.nenv, 1)] == ('compiled', 1)
    packed = _packed(data.nenv, 2)
    launcher._prepare_group(model, packed, 'fused_step')
    kernel = model._tables[(_device.__name__, 'fused_step', 'build', 2)]
    assert kernel is fused_step.build(model, G=2) and kernel.G == 2
    assert model._tables[(_device.__name__, 'fused_step', data.nenv, 2)] == ('compiled', 2)
    assert compile_.call_count == 2
