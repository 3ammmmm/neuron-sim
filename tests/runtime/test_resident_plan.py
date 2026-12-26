"""Planning checks require no runtime or device allocation."""

from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader


@pytest.fixture(scope='module')
def model():
    return loader.put_model(mujoco.MjModel.from_xml_string('<mujoco><option timestep="0.5"/></mujoco>'))


def clock(model):
    from neuron_sim.rigid.integrators.rk4_stage_time import kernel as _rk4_stage_time

    return _rk4_stage_time.build(model, stage=3)


def tick(name, source, target):
    from neuron_sim.runtime.resident_plan import Stage, Tensor

    return Stage(name, clock, {'time': source}, {'stage_time': target}, auxiliary={'stage_time': Tensor(())})


def chain():
    from neuron_sim.runtime.resident_plan import Plan, Tensor

    return Plan({'time': 'time'}, {'first': 'time', 'second': Tensor(()), 'final': 'time'}, (
        tick('one', 'time', 'first'), tick('two', 'time', 'second'), tick('three', 'first', 'final')),
        {'time': 'final'})


def nested():
    from neuron_sim.runtime.resident_plan import Plan, Stage

    child = chain()
    return Plan({'time': 'time'}, {'middle': 'time', 'result': 'time'}, (
        Stage('left', child, {'time': 'time'}, {'time': 'middle'}),
        Stage('right', child, {'time': 'middle'}, {'time': 'result'})), {'time': 'result'})


@pytest.mark.simulator
def test_scopes_and_exports(model):
    from neuron_sim.runtime.resident_plan import build

    program = build(model, nested())
    assert [step.path for step in program.steps] == [
        f'{scope}/{stage}' for scope in ('left', 'right') for stage in ('one', 'two', 'three')]
    assert program.steps[2].inputs == {'time': 'left/first'}
    assert program.steps[3].inputs == {'time': 'middle'}
    assert program.steps[5].inputs == {'time': 'right/first'}
    assert program.commits == {'time': 'result'}


@pytest.mark.simulator
def test_model_inheritance_and_restore(model):
    from neuron_sim.runtime.resident_plan import build

    other = replace(model, opt=replace(model.opt, timestep=2.0))
    left, right = nested().steps
    program = build(model, replace(nested(), steps=(replace(left, model=other), right)))
    assert all(step.model is other for step in program.steps[:3])
    assert all(step.model is model for step in program.steps[3:])
    for step, expected in ((program.steps[0], 2.), (program.steps[3], .5)):
        result = step.kernel.simulate_batch(np.zeros(step.kernel.shapes[0], np.float32))
        np.testing.assert_array_equal(result, expected)


@pytest.mark.simulator
def test_dead_storage_reuse(model):
    from neuron_sim.runtime.resident_plan import build

    plan = chain()
    plan = replace(plan, steps=(*plan.steps[:2], tick('three', 'second', 'final')),
                   workspace={'first': 'scratch', 'second': 'scratch'})
    program = build(model, plan)
    assert program.slots['first'] == program.slots['second'] != program.slots['final']


@pytest.mark.simulator
@pytest.mark.parametrize('source', ['first', 'time'])
def test_live_storage_cannot_be_reused(model, source):
    from neuron_sim.runtime.resident_plan import build

    plan = chain()
    later = 'second' if source == 'first' else 'first'
    steps = (plan.steps[0], tick('two', source, 'second'), tick('three', later, 'final'))
    with pytest.raises(ValueError, match='still live'):
        build(model, replace(plan, steps=steps, workspace={'first': 'work', 'second': 'work'}))


@pytest.mark.simulator
@pytest.mark.parametrize('target', ['time', 'first', 'outside'])
def test_forbidden_writes(model, target):
    from neuron_sim.runtime.resident_plan import build

    plan = chain()
    with pytest.raises(ValueError, match='overwrite'):
        build(model, replace(plan, steps=(*plan.steps[:2], tick('bad', 'second', target))))


@pytest.mark.simulator
@pytest.mark.parametrize('source', ['first', 'left/first', 'result', 'missing'])
def test_no_implicit_capture_or_forward_read(model, source):
    from neuron_sim.runtime.resident_plan import build

    left, right = nested().steps
    with pytest.raises(ValueError, match='undefined read'):
        build(model, replace(nested(), steps=(left, replace(right, inputs={'time': source}))))


@pytest.mark.simulator
def test_recursive_plan(model):
    from neuron_sim.runtime.resident_plan import build

    plan = nested()
    object.__setattr__(plan.steps[0], 'target', plan)
    with pytest.raises(ValueError, match='recursive plan'):
        build(model, plan)


@pytest.mark.simulator
def test_cyclic_values(model):
    from neuron_sim.runtime.resident_plan import build

    steps = (tick('one', 'second', 'first'), tick('two', 'first', 'second'), chain().steps[-1])
    with pytest.raises(ValueError, match='cyclic dependency'):
        build(model, replace(chain(), steps=steps))


@pytest.mark.simulator
def test_child_cannot_capture_unbound_parent_value(model):
    from neuron_sim.runtime.resident_plan import build

    left, right = nested().steps
    child = replace(right.target, steps=(tick('one', 'middle', 'first'), *right.target.steps[1:]))
    with pytest.raises(ValueError, match='right/one: undefined'):
        build(model, replace(nested(), steps=(left, replace(right, target=child))))


@pytest.mark.simulator
def test_explicit_kernel_port_names(model):
    from neuron_sim.runtime.resident_plan import Plan, Stage, build

    kernel = replace(clock(model), input_names=('start',), output_names=('end',))
    leaf = Stage('clock', kernel, {'start': 'time'}, {'end': 'next'}, auxiliary={'start': 'time', 'end': 'time'})
    program = build(model, Plan({'time': 'time'}, {'next': 'time'}, (leaf,), {'time': 'next'}))
    assert program.steps[0].inputs == {'start': 'time'}
    assert program.steps[0].outputs == {'end': 'next'}


@pytest.mark.simulator
@pytest.mark.parametrize('spec', [lambda Tensor: Tensor((1,)), lambda Tensor: Tensor((2,)),
                                  lambda Tensor: Tensor((), np.int32)])
def test_output_shape_and_dtype(model, spec):
    from neuron_sim.runtime.resident_plan import Tensor, build

    plan = chain()
    with pytest.raises(ValueError, match='stage_time'):
        build(model, replace(plan, values=dict(plan.values, first=spec(Tensor))))


@pytest.mark.simulator
@pytest.mark.parametrize('change', [lambda _conv: dict(inputs={}), lambda _conv: dict(outputs={'wrong': 'first'}),
                                    lambda _conv: dict(auxiliary={}),
                                    lambda _conv: dict(target=_conv.Schedule(())),
                                    lambda _conv: dict(target=_conv.LocalPlan(lambda: None))])
def test_bad_ports_or_non_leaf(model, change):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.runtime.resident_plan import build

    first, *rest = chain().steps
    with pytest.raises(ValueError, match='port mismatch|device leaf'):
        build(model, replace(chain(), steps=(replace(first, **change(_conv)), *rest)))


@pytest.mark.simulator
def test_physical_input_contract(model):
    from neuron_sim.runtime.resident_plan import build

    first, *rest = chain().steps
    for kernel in (replace(clock(model), shapes=((64, 2),)), replace(clock(model), input_dtypes=(np.int32,))):
        with pytest.raises(ValueError, match='time: expected'):
            build(model, replace(chain(), steps=(replace(first, target=kernel), *rest)))


@pytest.mark.simulator
def test_committed_storage_is_private(model):
    from neuron_sim.runtime.resident_plan import build

    with pytest.raises(ValueError, match='workspace'):
        build(model, replace(chain(), workspace={'final': 'scratch'}))


@pytest.mark.simulator
def test_bad_commit(model):
    from neuron_sim.runtime.resident_plan import build

    with pytest.raises(ValueError, match='flags: expected'):
        build(model, replace(chain(), outputs={'flags': 'final'}))


@pytest.mark.simulator
def test_unmaterialized_input_rejected_before_compile(model, monkeypatch):
    from neuron_sim.runtime import device as _device
    from neuron_sim.runtime.resident_plan import bind

    data = _device.DeviceData(1, np.float32, {'time': ((), np.dtype('float32'))}, {'time': [None]}, {})
    monkeypatch.setattr(_device, '_compile', lambda *_: pytest.fail('unexpected compile'))
    with pytest.raises(ValueError, match='not resident'):
        bind(model, data, chain())


@pytest.mark.simulator
def test_empty_batches(model):
    from neuron_sim.runtime import device as _device
    from neuron_sim.runtime.resident_plan import bind

    data = _device.DeviceData(0, np.float32, {'time': ((), np.dtype('float32'))}, {'time': []}, {})
    assert bind(model, data, chain()).run() == []
    assert not data.written
