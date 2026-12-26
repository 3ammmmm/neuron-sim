"""State the step carries without a kernel, host forms of extensions on the simulator, declared-state writes."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.runtime import attach, launcher, plan, step_extension
from neuron_sim.runtime.layout import FieldSpec
from neuron_sim.sim import Sim
from neuron_sim.types import Binding

MODEL = 'pendula'
NENV = 2


def carried():
    """Carried state ``test_history`` (three reals per environment)."""
    spec = FieldSpec('test_history', (3,), 'real', 'pre_step', 'test_history')
    return step_extension.carried('test_carried', (spec,))


def counter():
    """An ``advance`` extension whose host form adds one to its own field ``test_count``; it has no kernel."""
    binding = Binding('test_counter', ('test_count',), ('test_count',))

    def run(model, data):
        return data.replace(test_count=data.test_count + 1)

    def build(model, G=1):
        raise NotImplementedError('test_counter has no kernel')

    return plan.StepExtension(binding, 'advance', (FieldSpec('test_count', (), 'real', 'advance', 'test_count'),),
                              implementation=plan.Implementation(binding, run, build, host=True))


def history():
    return np.arange(NENV * 3, dtype=np.float32).reshape(NENV, 3)


def test_carried_state_schedules_nothing():
    sim = Sim(ns.asset(MODEL), NENV, 'reference')
    plain = [(step.kind, step.name) for step in plan.build_plan(sim._model).steps]
    step_extension.enable(sim, carried(), test_history=history())
    assert [(step.kind, step.name) for step in plan.build_plan(sim._model).steps] == plain


def test_carried_state_is_kept_written_and_reset():
    sim = Sim(ns.asset(MODEL), NENV, 'reference')
    start = history()
    step_extension.enable(sim, carried(), test_history=start)
    sim.step(2)
    assert_array_equal(step_extension.read_state(sim)['test_history'], start)
    attach.write_state(sim, test_history=start + 1)
    sim.step()
    assert_array_equal(step_extension.read_state(sim)['test_history'], start + 1)
    sim.reset([1])
    expected = start + 1
    expected[1] = start[1]
    assert_array_equal(step_extension.read_state(sim)['test_history'], expected)


def test_carried_state_has_no_implementation():
    item = carried()
    model = Sim(ns.asset(MODEL), NENV, 'reference')._model
    implemented = replace(item, implementation=plan.Implementation(item.binding, lambda m, d: d, lambda m, G=1: None))
    with pytest.raises(ValueError, match='carried state'):
        step_extension.with_extensions(model, implemented)


def test_host_implementation_on_the_reference_device():
    sim = Sim(ns.asset(MODEL), NENV, 'reference')
    step_extension.enable(sim, counter())
    sim.step(3)
    assert_array_equal(step_extension.read_state(sim)['test_count'], np.full(NENV, 3, np.float32))


@pytest.mark.simulator
def test_host_implementation_runs_on_the_simulator():
    sim = Sim(ns.asset(MODEL), NENV, 'sim')
    step_extension.enable(sim, counter())
    sim.step(3)
    assert_array_equal(step_extension.read_state(sim)['test_count'], np.full(NENV, 3, np.float32))
    records = [record for record in launcher.last_run()['steps'] if record['segment'] == 'test_counter']
    assert [(record['execution'], record['kernel']) for record in records] == [
        ('host', ops.label('test_counter', 'host'))] * 3


@pytest.mark.simulator
def test_carried_state_on_the_simulator():
    sim = Sim(ns.asset(MODEL), NENV, 'sim')
    start = history()
    step_extension.enable(sim, carried(), test_history=start)
    sim.step()
    attach.write_state(sim, test_history=start * 2)
    sim.step()
    assert_array_equal(step_extension.read_state(sim)['test_history'], start * 2)
