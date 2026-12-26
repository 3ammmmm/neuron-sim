"""One emitted program versus independent public group launches.
"""

from contextvars import Context
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader, plan
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import make_contact_layout
from tests.constraint.core.test_constraint_assemble import _compiled
from tests.runtime.fused.test_fused_collision import XML, scene
from tests.runtime.fused.test_fused_constraint_solve import _limited
from tests.runtime.test_resident_rk4_kernel import frame, spring
from tests.support.segment_chip_measure import mjref, segments


@pytest.fixture(autouse=True)
def enable_fusion():
    with plan.fused():
        yield


@pytest.mark.simulator
def test_context_and_cached_routes(monkeypatch):
    model, data = _limited()
    dispatch = Mock(return_value=(data, dict(segment='velocity', device='trn', execution='chip', launches=[])))
    prepare = Mock()
    monkeypatch.setattr(launcher, '_dispatch', dispatch)
    monkeypatch.setattr(launcher, '_prepare_group', prepare)

    def run_default():
        assert not plan.fusion_enabled()
        launcher.run_plan(model, data, device='trn')
        assert set(launcher.last_run()) == {'segment', 'device', 'execution', 'kernel', 'nstep', 'steps'}
        assert len(launcher.last_run()['steps']) > 1

    isolated = Context()
    isolated.run(run_default)
    cold = set(model._tables)
    isolated.run(run_default)
    assert set(model._tables) == cold
    assert {key[1] for key in cold if key[0] == launcher.__name__} == {'plan'}
    prepare.assert_not_called()
    def fail_nested():
        with plan.fused():
            with plan.fused():
                assert plan.fusion_enabled()
            assert plan.fusion_enabled()
            raise RuntimeError

    with pytest.raises(RuntimeError):
        isolated.run(fail_nested)
    for _ in range(2):
        launcher.run_plan(model, data, device='trn')
        assert launcher.last_run()['path'] == 'step'
        assert dispatch.call_args.args[2] == 'fused_step'
        isolated.run(run_default)
    prepare.assert_called_once_with(model, data, 'fused_step')


def validation(name):
    return mjref.with_options(testing.model(name), segments.SOLVER_POINTS['validation'])


@pytest.mark.simulator
@pytest.mark.parametrize('prefix', [False, True])
def test_unqualified_cold_and_warm(monkeypatch, prefix):
    from neuron_sim.runtime import device as _device

    steps = [plan.Step('segment', 'velocity', 'velocity', 'smooth')] if prefix else []
    schedule = plan.Plan(steps) if prefix else SimpleNamespace(steps=())
    cache = {}

    def cached(key, build):
        assert key[1] == 'plan'
        if key not in cache:
            cache[key] = build()
        return cache[key]

    model = SimpleNamespace(cache=cached)
    data = SimpleNamespace(nenv=7)
    build = Mock(return_value=schedule)
    dispatch = Mock(return_value=(data, dict(segment='velocity', execution='chip', device='trn', launches=[])))
    monkeypatch.setattr(plan, 'build_plan', build)
    monkeypatch.setattr(launcher, '_dispatch', dispatch)
    previous = _device.last_allocations()
    for attempt in (1, 2):
        assert launcher.run_plan(model, data, device='trn') is data
        assert dispatch.call_count == attempt * len(steps)
        assert launcher.last_run() == dict(segment='plan', device='trn', execution='chip', kernel=None,
                                           nstep=1, steps=[dispatch.return_value[1]] * len(steps))
        assert _device.last_allocations() == previous
    build.assert_called_once_with(model)


@pytest.mark.simulator
def test_failed_preparation_precedes_dispatch(monkeypatch):
    from neuron_sim.runtime import conv as _conv

    model, data = _limited()
    original = [step.name for step in plan.build_plan(model).steps]
    events = []

    def prepare(model, data, name):
        events.append(('prepare', name))
        if name in ('fused_step', 'fused_constraint_solve'):
            raise _conv.CapacityError(name)

    def dispatch(model, data, name, device):
        events.append(('dispatch', name))
        return data, dict(segment=name, device=device, execution='chip', launches=[])

    monkeypatch.setattr(launcher, '_prepare_group', prepare)
    monkeypatch.setattr(launcher, '_dispatch', dispatch)
    preparation = [('prepare', name) for name in ('fused_step', 'fused_smooth', 'fused_constraint_solve')]
    for attempt in (1, 2):
        launcher.run_plan(model, data, device='trn')
        assert events == preparation + [('dispatch', name) for name in original] * attempt
        assert launcher.last_run()['path'] == 'segments'
        assert launcher.last_run()['fallback_reason'] == 'fused_step; fused_constraint_solve'


def contact_rk4():
    return mujoco.MjModel.from_xml_string('''<mujoco>
      <option integrator="RK4" solver="CG" iterations="3" ls_iterations="3"><flag island="disable"/></option>
      <worldbody><geom type="plane" size="1 1 .1"/><body pos="0 0 .09">
      <joint type="slide" axis="0 0 1"/><geom size=".1"/></body></worldbody></mujoco>''')


def identical(expected, actual, names):
    for name in names:
        left, right = expected[name], actual[name]
        assert left.shape == right.shape and left.dtype == right.dtype, name
        assert np.isfinite(right).all() and left.tobytes() == right.tobytes(), name


@pytest.mark.simulator
@pytest.mark.parametrize('name,size', [('humanoid', 7), ('boxstack', 1), ('pendula', 129)])
def test_groups(name, size):
    from neuron_sim.runtime.fused import fused_step

    source = validation(name)
    source.opt.iterations, source.opt.ls_iterations = 1, 3
    model = loader.put_model(source).cast(np.float32)
    data = loader.put_data(source, testing.states(source, size, 14), model, np.float32)
    expected = data
    for module in fused_step.GROUPS:
        expected = launcher.run_segment(model, expected, module.BINDING.segment, device='sim')
    kernel = fused_step.build(model)
    assert not set(kernel.reads).intersection(('M', 'qLD', 'contact_geom', 'efc_J', 'qacc', 'qacc_smooth'))
    assert {'M', 'qLD', 'efc_J', 'qacc', 'qacc_smooth', 'time'} <= set(kernel.writes)
    identical(vars(expected), vars(kernel.simulate(data)), kernel.writes)


@pytest.mark.simulator
@pytest.mark.parametrize('name,counts', [('humanoid', (4, 8, 8)), ('mujoco_humanoid', (159, 273, 273))])
def test_capacity(name, counts):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.runtime.fused import fused_step

    source, model = scene(name)
    slots = make_contact_layout(model)
    assert (slots.npair, slots.ncand, slots.ncon_max) == counts
    assert source.opt.disableflags == (32768 if name == 'humanoid' else 0)
    kernel = fused_step.build(model)
    assert 0 < kernel.live_peak == kernel.sbuf_peak <= _conv.CAPACITY
    assert kernel.sbuf_estimate >= kernel.sbuf_peak and kernel.sbuf_allocated is None
    if name == 'mujoco_humanoid':
        assert testing.model(XML).opt.disableflags == 0
        with pytest.raises(_conv.CapacityError):
            fused_step.build(model, 2)


@pytest.mark.compiled
def test_compiled(tmp_path):
    from neuron_sim.runtime.fused import fused_step

    model, data = _limited()
    expected = data
    for module in fused_step.GROUPS:
        if module is fused_step.collision:
            continue
        leaf = module.build(model)
        if leaf.output_names is None:
            leaf = replace(leaf, output_names=leaf.writes)
        expected = expected.replace(**_compiled(leaf, expected, tmp_path / leaf.segment))
    kernel = fused_step.build(model)
    identical(vars(expected), _compiled(kernel, data, tmp_path / 'step'), kernel.writes)


@pytest.mark.simulator
def test_bad_handoff(monkeypatch):
    from neuron_sim.runtime.fused import fused_step
    from neuron_sim.solver.newton.solve_newton import kernel as solve_newton

    model, data = _limited()
    expected = launcher.run_plan(model, data, device='sim')
    emit = solve_newton.emit

    def reverse(context, model, constants):
        jacobian = context.fields['efc_J']
        context.issue('neg', jacobian, jacobian)
        return emit(context, model, constants)

    monkeypatch.setattr(solve_newton, 'emit', reverse)
    wrong = fused_step.build(model).simulate(data)
    with pytest.raises(AssertionError, match='efc_J'):
        identical(vars(expected), vars(wrong), ('efc_J',))
    assert not np.array_equal(wrong.qacc, expected.qacc)


@pytest.mark.simulator
def test_rk4_spring():
    from neuron_sim.runtime.fused import fused_step
    from tests.support import kernel_contract_checks as _testing

    source, model, _ = spring()
    data, states = frame(source, model, 7, 3)
    for state in states:
        mujoco.mj_step(source, state)
    actual = fused_step.build(model).simulate(data)
    fields = ('qpos', 'qvel', 'act', 'time')
    expected = {key: np.asarray([getattr(state, key) for state in states], np.float32) for key in fields}
    _testing.assert_kernel_fields('step', '*', vars(actual), expected)


@pytest.mark.simulator
def test_rk4_contact(monkeypatch):
    from neuron_sim.runtime.fused import fused_step

    source = contact_rk4()
    model = loader.put_model(source).cast(np.float32)
    data, _ = frame(source, model, 1, 3)
    first = launcher.run_plan(model, data, device='sim', nstep=0)
    expected = launcher.run_plan(model, data, device='sim')
    calls = []
    evaluate = fused_step._Step.evaluate

    def count(context, model, groups, batch):
        calls.append(groups)
        evaluate(context, model, groups, batch)

    monkeypatch.setattr(fused_step._Step, 'evaluate', count)
    result = fused_step.build(model).simulate(data)
    assert len(calls) == 4 and all(groups[1] and groups[2][-1] == 'solve_cg' for groups in calls)
    identical(vars(expected), vars(result), ('qpos', 'qvel', 'qacc', 'qacc_warmstart', 'time'))
    identical(vars(first), vars(result), ('contact_dist', 'efc_J', 'qacc_smooth'))
