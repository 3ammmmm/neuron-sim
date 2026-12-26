"""RK4 build identities, structural callbacks and simulator launches; no chip runs."""

from collections import Counter
from dataclasses import dataclass, replace
from inspect import getclosurevars

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader, plan
from tests.support import fixtures as testing
from neuron_sim.rigid.integrators.integrate_rk4.static import stage_model
from tests.rigid.integrators.test_rk4_smooth_stages_behaviour import _spring

pytestmark = pytest.mark.simulator


@dataclass(frozen=True)
class Launch:
    """Test-side attribution. Build identifies a live JIT function, not a compiled NEFF."""

    step: int
    stage: str
    ordinal: int
    kernel: str
    build: int
    batch: int
    valid: int


def _stages(model):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.rigid.integrators import rk4_plan as _rk4_plan
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble
    from neuron_sim.rigid.integrators.integrate_rk4 import kernel as integrate_rk4

    integration = integrate_rk4.build(model)
    assert isinstance(integration, _rk4_plan.Integration)
    assert integrate_rk4.build(model) is integration
    bound = getclosurevars(integration.run).nonlocals
    schedule = plan.build_plan(stage_model(model))
    assert schedule.steps[-1].name == integration.segment
    forward = []
    for step, node in zip(plan.forward_steps(schedule), bound['forward'], strict=True):
        if step.kind != 'segment':
            assert step.kind in ('copy', 'zero') and node == step
            continue
        assert node.segment == step.name
        if step.name == 'contact_assemble':
            assert isinstance(node, contact_assemble.Assembly)
            assert node.steps and all(isinstance(child, _conv.Kernel) for child in node.steps)
            forward.append(node.steps)
        else:
            assert isinstance(node, _conv.Kernel)
            forward.append((node,))
    assert forward
    half, full = bound['half'], bound['full']
    assert half.segment == full.segment == 'rk4_stage_state'
    assert half.function is not full.function
    assert (bound['rotation'] is not None) == (model.nq != model.nv)
    assert (bound['finish'].segment, bound['commit'].segment) == ('rk4_finish', 'rk4_commit')
    rotation = [(bound['rotation'],)] if bound['rotation'] is not None else []
    for stage, state in zip(('F1', 'F2', 'F3'), (half, half, full), strict=True):
        yield stage, [(state,), *rotation, *forward]
    yield 'finish', [(bound['finish'],), (bound['commit'],)]


def _expected(model, nenv, step):
    """F0 is supplied. Each contact assembly runs its children within a batch."""
    records = []
    for stage, groups in _stages(model):
        for group in groups:
            width = 128 * group[0].G
            for batch, start in enumerate(range(0, nenv, width)):
                for leaf in group:
                    assert leaf.G == group[0].G
                    records.append(Launch(step, stage, len(records), leaf.segment, id(leaf.function),
                                          batch, min(width, nenv - start)))
    return records


def _check(expected, observed):
    assert len(observed) == len(expected), 'launch count'
    for want, got in zip(expected, observed, strict=True):
        assert got.step == want.step, 'step boundary'
        assert got.stage == want.stage, 'stage attribution'
        assert got.ordinal == want.ordinal, 'call ordinal'
        assert got.kernel == want.kernel, 'leaf order'
        assert got.build == want.build, 'build identity'
        assert (got.batch, got.valid) == (want.batch, want.valid), 'environment batch'


def _attribute(calls, nenv, step):
    """Construct missing metadata from observed state boundaries and per-stage occurrences."""
    records = []
    stage = 'F0'
    states = 0
    occurrences = Counter()
    for ordinal, leaf in enumerate(calls):
        width = 128 * leaf.G
        batches = (nenv + width - 1) // width
        if leaf.segment == 'rk4_stage_state':
            stage = f'F{1 + states // batches}'
            states += 1
        elif leaf.segment == 'rk4_finish':
            stage = 'finish'
        build = id(leaf.function)
        batch = occurrences[stage, build] % batches
        occurrences[stage, build] += 1
        records.append(Launch(step, stage, ordinal, leaf.segment, build, batch, min(width, nenv - batch * width)))
    return records


@pytest.fixture(scope='module', params=['pendula', 'humanoid', 'boxstack'])
def model(request):
    source = testing.model(request.param)
    source.opt.integrator = mujoco.mjtIntegrator.mjINT_RK4
    model = loader.put_model(source).cast(np.float32)
    if request.param in ('humanoid', 'boxstack'):
        assert any(step.name == 'contact_assemble' for step in plan.forward_steps(plan.build_plan(stage_model(model))))
    return model


def _structural_calls(model, nenv):
    """Drive the real LocalPlan with shape-only outputs; no kernel execution."""
    from neuron_sim.rigid.integrators import rk4_plan as _rk4_plan
    from neuron_sim.rigid.integrators.integrate_rk4 import kernel as integrate_rk4

    data = loader.make_data(model, nenv, np.float32).replace(time=np.arange(nenv, dtype=np.float32))
    calls = []
    clocks = []

    def expand(leaf, *args):
        calls.append(leaf)
        if leaf.segment == 'rk4_stage_state':
            clocks.append(args[leaf.reads.index('time')].reshape(-1))
        outputs = []
        for name in _rk4_plan._outputs(leaf):
            field = data.qvel if name == 'position_rate' else getattr(data, name)
            outputs.append(np.zeros((128, leaf.G, *field.shape[1:]), dtype=field.dtype))
        return tuple(outputs)

    integration = integrate_rk4.build(model)
    integration.run(data, expand)
    width = 128 * integration.G
    padded = np.pad(data.time, (0, -nenv % width)).reshape(-1, width)
    np.testing.assert_array_equal(np.asarray(clocks).reshape(-1, width), np.tile(padded, (3, 1)))
    return calls


@pytest.mark.parametrize('nenv', [0, 1, 128, 259])
def test_plan_expansion(model, nenv):
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble

    expected = _expected(model, nenv, 1)
    calls = _structural_calls(model, nenv)
    _check(expected, _attribute(calls, nenv, 1))
    if not nenv:
        assert not calls
        return
    assert {event.stage for event in expected} == {'F1', 'F2', 'F3', 'finish'}
    nested = {id(leaf.function) for leaf in calls if isinstance(leaf, contact_assemble.ContactKernel)}
    for build in nested:
        assert {event.stage for event in expected if event.build == build} == {'F1', 'F2', 'F3'}
    repeated = [event for event in expected if event.kernel == 'kinematics' and event.batch == 0]
    assert [event.stage for event in repeated] == ['F1', 'F2', 'F3']
    assert len({event.build for event in repeated}) == 1


@pytest.mark.parametrize('scene,nenv,steps', [('spring', 129, 2), ('pendula', 1, 1)])
def test_simulator_launches(monkeypatch, scene, nenv, steps):
    from neuron_sim.runtime import conv as _conv

    if scene == 'spring':
        source, state = _spring(1.)
    else:
        source = testing.model(scene)
        source.opt.integrator = mujoco.mjtIntegrator.mjINT_RK4
        source.opt.iterations = source.opt.ls_iterations = 2
        state = mujoco.MjData(source)
    model = loader.put_model(source).cast(np.float32)
    data = loader.put_data(source, [state] * nenv, model, np.float32)
    monkeypatch.setattr(launcher, '_last_run', None)
    monkeypatch.setattr(launcher, '_recorder', None)
    simulate = _conv.Kernel.simulate_batch
    completed = []

    def observe(leaf, *args):
        outputs = simulate(leaf, *args)
        completed.append(leaf)
        return outputs

    monkeypatch.setattr(_conv.Kernel, 'simulate_batch', observe)
    for step in range(1, steps + 1):
        data = launcher.run_plan(model, data, device='sim', nstep=0)
        completed.clear()
        expected = _expected(model, data.nenv, step)
        data, info = _conv.run_segment(model, data, 'integrate_rk4')
        _check(expected, _attribute(completed, data.nenv, step))
        assert info['executed'] == 'simulator'
        counts = Counter()
        for record, leaf in zip(info['steps'], completed, strict=True):
            assert record['executed'] == 'simulator'
            assert record['kernel'] == leaf.segment
            assert record['instructions'] == leaf.instructions
            assert record['sbuf_peak'] == leaf.sbuf_peak
            counts.update(leaf.instructions)
        assert info['instructions'] == dict(counts)
        assert info['sbuf_peak'] == max(leaf.sbuf_peak for leaf in completed)


@pytest.fixture(scope='module')
def structural_trace(model):
    nenv = 259
    return _expected(model, nenv, 2), _structural_calls(model, nenv), nenv


@pytest.mark.parametrize('fault,reason', [
    ('missing', 'launch count'), ('duplicate', 'launch count'), ('stage', 'stage attribution'),
    ('batch', 'environment batch'), ('tail', 'environment batch'), ('cumulative', 'launch count'),
    ('stale', 'step boundary'), ('ordinal', 'call ordinal'), ('alias', 'build identity'), ('order', 'leaf order'),
])
def test_constructed_record_faults(structural_trace, fault, reason):
    expected, calls, nenv = structural_trace
    records = _attribute(calls, nenv, 2)
    _check(expected, records)
    target = next(event for event in records if event.stage == 'F2' and event.kernel == 'kinematics')
    index = target.ordinal
    if fault == 'missing':
        records.pop(index)
    elif fault == 'duplicate':
        records.insert(index, target)
    elif fault == 'stage':
        records[index] = replace(target, stage='F1')
    elif fault == 'batch':
        records[index] = replace(target, batch=1)
    elif fault == 'tail':
        records[-1] = replace(records[-1], valid=128)
    elif fault == 'cumulative':
        records = _attribute(calls, nenv, 1) + records
    elif fault == 'stale':
        records[index] = replace(target, step=1)
    elif fault == 'ordinal':
        records[index] = replace(target, ordinal=index - 1)
    elif fault == 'alias':
        full = next(event for event in records if event.stage == 'F3')
        records[full.ordinal] = replace(full, build=records[0].build)
    elif fault == 'order':
        other = next(event for event in records if event.stage == 'F2' and event.kernel == 'com_pos')
        records[index] = replace(other, ordinal=index)
        records[other.ordinal] = replace(target, ordinal=other.ordinal)
    with pytest.raises(AssertionError, match=reason):
        _check(expected, records)
