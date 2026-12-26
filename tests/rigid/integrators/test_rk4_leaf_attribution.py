"""Ordered RK4 launch contracts, independent of timing and device counters."""

from dataclasses import dataclass, replace

import mujoco
import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.runtime import loader, plan
from tests.support import fixtures as testing
from neuron_sim.rigid.integrators.integrate_rk4.static import stage_model
from tests.rigid.integrators.test_rk4_stage_launch_identity import _structural_calls

pytestmark = pytest.mark.simulator


@dataclass(frozen=True)
class Call:
    stage: str
    path: tuple[str, ...]
    leaf: str
    batch: int
    child: int | None = None
    regions: tuple[str, ...] = ()


def _expand(model, node, path, batches):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble

    if isinstance(node, _conv.Schedule):
        for name in node.steps:
            if name in path:
                raise ValueError(f'recursive schedule: {path + (name,)}')
            yield from _expand(model, _build(model, name), (*path, name), batches)
    elif isinstance(node, contact_assemble.Assembly):
        for batch in batches:
            for index, leaf in enumerate(node.steps):
                yield Call('', path, leaf.segment, batch, index, leaf.regions)
    elif isinstance(node, _conv.Kernel):
        for batch in batches:
            yield Call('', path, node.segment, batch)
    else:
        raise ValueError(f'unknown composite: {path}')


def _build(model, name):
    return ops.locate(name, 'kernel').build(model, G=1)


def _forward(model, batches):
    for step in plan.forward_steps(plan.build_plan(model)):
        if step.kind not in ('copy', 'zero'):
            yield from _expand(model, _build(model, step.name), ('forward', step.name), batches)


def expected_calls(model, nenv, *, whole_step=False):
    """G=1. Integration consumes F0; only the enclosing step launches it."""
    if nenv < 0:
        raise ValueError('negative environment count')
    batches = range((nenv + 127) // 128)
    result = []
    if whole_step:
        result.extend(replace(call, stage='F0') for call in _forward(model, batches))
    forward = tuple(_forward(stage_model(model), batches))
    for stage in ('F1', 'F2', 'F3'):
        result.extend(Call(stage, ('state',), 'rk4_stage_state', batch) for batch in batches)
        if model.nq != model.nv:
            result.extend(Call(stage, ('state',), 'rk4_position_rate', batch) for batch in batches)
        result.extend(replace(call, stage=stage) for call in forward)
    for name in ('rk4_finish', 'rk4_commit'):
        result.extend(Call('finish', ('finish',), name, batch) for batch in batches)
    return tuple(result)


def validate_records(model, nenv, records, *, whole_step=False):
    """One (unique launch ID, Call) per physical launch, in dispatch order."""
    expected = expected_calls(model, nenv, whole_step=whole_step)
    records = tuple(records)
    if len(records) != len(expected):
        raise ValueError(f'launch count: {len(records)} != {len(expected)}')
    seen = set()
    for ordinal, (want, (identity, got)) in enumerate(zip(expected, records, strict=True)):
        if identity in seen:
            raise ValueError(f'duplicate launch ID at {ordinal}')
        seen.add(identity)
        if got != want:
            raise ValueError(f'launch {ordinal}: expected {want}, got {got}')


@pytest.fixture(scope='module', params=('pendula', 'humanoid', 'boxstack'))
def model(request):
    source = testing.model(request.param)
    source.opt.integrator = mujoco.mjtIntegrator.mjINT_RK4
    return loader.put_model(source).cast(np.float32)


def _observed(model, nenv):
    """Read actual Integration.run callbacks, not the expected forward list."""
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble

    batches = (nenv + 127) // 128
    states = contacts = 0
    counts = {}
    stage = 'F0'
    for ordinal, leaf in enumerate(_structural_calls(model, nenv)):
        name = leaf.segment
        if name == 'rk4_stage_state':
            stage = f'F{1 + states // batches}'
            states += 1
            contacts = 0
        elif name == 'rk4_finish':
            stage = 'finish'
        key = stage, name
        batch = counts.get(key, 0)
        counts[key] = batch + 1
        if isinstance(leaf, contact_assemble.ContactKernel):
            assembly = contact_assemble.build(stage_model(model))
            batch, child = divmod(contacts, len(assembly.steps))
            contacts += 1
            assert leaf is assembly.steps[child]
            call = Call(stage, ('forward', 'contact_assemble'), name, batch, child, leaf.regions)
        else:
            path = ('forward', name)
            if name in ('rk4_stage_state', 'rk4_position_rate'):
                path = ('state',)
            elif stage == 'finish':
                path = ('finish',)
            call = Call(stage, path, name, batch)
        yield ordinal, call


@pytest.mark.parametrize('nenv', [0, 1, 129])
def test_integration_callbacks(model, nenv):
    from neuron_sim.rigid.integrators import rk4_plan as _rk4_plan
    from neuron_sim.rigid.integrators.integrate_rk4 import kernel as integrate_rk4

    assert isinstance(integrate_rk4.build(model), _rk4_plan.Integration)
    validate_records(model, nenv, _observed(model, nenv))


def test_whole_step(model):
    calls = expected_calls(model, 1, whole_step=True)
    assert [call.stage for call in calls if call.leaf == 'kinematics'] == ['F0', 'F1', 'F2', 'F3']
    assert [call.leaf for call in calls if call.stage == 'finish'] == ['rk4_finish', 'rk4_commit']
    for stage in ('F0', 'F1', 'F2', 'F3'):
        dynamics = model if stage == 'F0' else stage_model(model)
        logical = [step.name for step in plan.forward_steps(plan.build_plan(dynamics)) if step.kind == 'segment']
        assert [call.path[1] for call in calls if call.stage == stage and call.path[0] == 'forward'
                and call.child in (None, 0)] == logical
    validate_records(model, 1, enumerate(calls), whole_step=True)
    with pytest.raises(ValueError, match='launch count'):
        validate_records(model, 1, enumerate(call for call in calls if call.stage != 'F0'), whole_step=True)


def test_reject_bad_records(model):
    records = list(_observed(model, 1))
    first, second, third = [index for index, call in records if call.leaf == 'kinematics']
    missing = [row for row in records if not (row[1].stage == 'F2' and row[1].path[0] == 'forward')]
    with pytest.raises(ValueError, match='launch count'):
        validate_records(model, 1, missing)
    with pytest.raises(ValueError, match='launch count'):
        validate_records(model, 1, [*records, records[-1]])
    swapped = [row for stage in ('F2', 'F1', 'F3', 'finish') for row in records if row[1].stage == stage]
    with pytest.raises(ValueError, match='expected'):
        validate_records(model, 1, swapped)
    mislabeled = records.copy()
    mislabeled[second] = (second, records[first][1])
    with pytest.raises(ValueError, match='expected'):
        validate_records(model, 1, mislabeled)
    merged = records.copy()
    merged[third] = (first, records[third][1])
    with pytest.raises(ValueError, match='duplicate launch ID'):
        validate_records(model, 1, merged)
    with pytest.raises(ValueError, match='expected'):
        validate_records(model, 1, [*records[:-2], records[-1], records[-2]])


def test_contact_identity(model):
    records = list(_observed(model, 1))
    nested = [(index, call) for index, call in records if call.child is not None]
    if not nested:
        assert 'contact_assemble' not in [step.name for step in plan.build_plan(stage_model(model)).steps]
        return
    index, call = nested[0]
    for wrong in (replace(call, path=('forward', call.leaf)), replace(call, child=1),
                  replace(call, regions=()), replace(call, leaf='contact_assemble')):
        records[index] = (index, wrong)
        with pytest.raises(ValueError, match='expected'):
            validate_records(model, 1, records)


def test_split_contact_batch_order():
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble

    source = testing.model('boxstack')
    dynamics = stage_model(loader.put_model(source).cast(np.float32))
    assembly = contact_assemble.build(dynamics)
    leaf = assembly.steps[0]
    split = replace(assembly, steps=(leaf, leaf))
    path = ('forward', 'contact_assemble')
    calls = list(_expand(dynamics, split, path, range(2)))
    assert [(call.batch, call.child) for call in calls] == [(0, 0), (0, 1), (1, 0), (1, 1)]
    assert all(call.path == path and call.leaf == leaf.segment for call in calls)


def test_schedule_preserves_repeated_children(model):
    from neuron_sim.runtime import conv as _conv

    schedule = _conv.Schedule(('kinematics', 'com_pos', 'kinematics'))
    path = ('forward', 'composite')
    calls = list(_expand(model, schedule, path, range(2)))
    assert [(call.path, call.leaf, call.batch) for call in calls] == [
        ((*path, name), name, batch) for name in schedule.steps for batch in (0, 1)]
    with pytest.raises(ValueError, match='recursive schedule'):
        list(_expand(model, _conv.Schedule(('composite',)), path, range(1)))
    with pytest.raises(ValueError, match='unknown composite'):
        list(_expand(model, _conv.LocalPlan(None), path, range(1)))
