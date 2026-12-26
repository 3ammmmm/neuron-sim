"""Public Sim steps, with the compiled PBD outputs fed back through the same launcher."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.runtime import launcher
from neuron_sim.pbd.core import step_pbd
from neuron_sim.sim import Sim
from neuron_sim.pbd.core import pbd_step_state as ports
from neuron_sim.pbd.core.pbd_batch_state import reference as batch
from neuron_sim.pbd.core.pbd_compliant_step.reference import pbd_compliant_step
from neuron_sim.pbd.core.pbd_distance_step.reference import pbd_distance_step
from tests.support import compiled
from tests.support.chip_probe import resources
from tests.runtime.test_step_extension_behaviour import XML
from tests.pbd.core.test_pbd_step_entry import _check
from tests.pbd.core.test_pbd_step_state import FRAME, MIXED, edges, frame, mixed, scene

pytestmark = pytest.mark.simulator


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def level(request, monkeypatch, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.pbd.core import pbd_step_entry

    original = pbd_step_entry.StepKernel.simulate_batch
    launches = []

    def launch(kernel, *args):
        from nki import _config

        assert kernel.G == 1 and 0 < kernel.sbuf_peak <= _conv.CAPACITY
        launches.append(kernel.plan.mode)
        if request.param == 'nki':
            with _testing.simulator_only():
                return original(kernel, *args)
        folder = tmp_path_factory.mktemp('public_pbd')
        compile_trn2 = compiled.namespace()['compile_trn2']
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        log = (folder / 'log-neuron-cc.txt').read_text()
        assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
        report = resources(folder)
        assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        return outputs

    monkeypatch.setattr(pbd_step_entry.StepKernel, 'simulate_batch', launch)
    yield launches
    launcher.set_recorder(None)


def _step(sim, device, level, mode, active, steps=1):
    from tests.support import kernel_contract_checks as _testing

    level.clear()
    if device == 'sim':
        with _testing.simulator_only():
            sim.step(steps)
    else:
        sim.step(steps)
    trace = launcher.last_run()['steps']
    records = [entry for entry in trace if entry['segment'] == 'step_pbd']
    assert len(records) == steps and trace[-1] == records[-1]
    batches = (active + 127) // 128 if device == 'sim' else 0
    assert level == [mode] * (steps * batches)
    for record in records:
        assert record['device'] == device
        if device == 'sim':
            assert record['execution'] == 'simulator' and len(record['steps']) == batches
            assert all(leaf['kernel'] == 'pbd_step_entry' for leaf in record['steps'])
        else:
            assert record['execution'] == 'reference'
    return step_pbd.read_state(sim)


def _clock(sim, number):
    rigid = sim.read('time', 'qpos', 'qvel')
    assert_array_equal(rigid['time'], number * .5)
    assert_array_equal(rigid['qpos'], number * .25)
    assert_array_equal(rigid['qvel'], .5)


def _trajectory(actual, reference, enabled):
    worst = 0.
    for name in ('position', 'velocity', 'history_multiplier', 'distance_multiplier', 'area_multiplier',
                 'angle_multiplier'):
        target = reference.data[name][enabled].astype(float)
        scale = abs(target)
        if name == 'velocity':
            scale = (abs(reference.data['original_position'][enabled].astype(float))
                     + abs(reference.data['position'][enabled].astype(float))) / .5
        error = abs(actual[name][enabled].astype(float) - target)
        ratio = float((error / (16 * np.finfo(np.float32).eps * (1 + scale))).max(initial=0.))
        assert ratio <= 1, (name, ratio)
        worst = max(worst, ratio)
    return worst


def _start(device, plan, inputs, enabled=None):
    count = len(inputs['position'])
    sim = Sim(XML, count, device)
    sim.write(qvel=np.full((count, 1), .5, np.float32))
    step_pbd.enable(sim, plan, enabled=enabled, **inputs)
    before = step_pbd.read_state(sim)
    sim.forward()
    assert 'step_pbd' not in [entry['segment'] for entry in launcher.last_run()['steps']]
    sim.step(0)
    _clock(sim, 0)
    for name, value in step_pbd.read_state(sim).items():
        assert_array_equal(value, before[name])
    return sim


@pytest.mark.parametrize('device', ['reference', 'sim'])
@pytest.mark.parametrize('count', [1, 130])
def test_mixed_groups(level, device, count):
    plan = replace(MIXED, schedule=((('distance', 'angle', 'area'), ('distance',)),))
    inputs = scene(count, np.float32)
    inputs['velocity'][::2, 0] = 3
    inputs['velocity'][1:2, 1] = 4
    inputs['acceleration'][:, 0] = 8
    inputs['acceleration'][-1, 3, 2] = 1.5
    inputs['families']['distance'][0][:] += 2**40
    enabled = np.ones(count, bool)
    enabled[1:2] = False
    sim = _start(device, plan, inputs, enabled)
    initial = step_pbd.read_state(sim)
    previous = independent = None
    for number in (1, 2):
        if number == 2:
            plan = replace(plan, schedule=((('area',), ('angle', 'distance')),))
            mask = inputs['families']['distance'][3]
            mask[::3, 1] = False
            step_pbd.set_activity(sim, schedule=plan.schedule, distance=mask)
        bound = ports.bind(plan, previous=previous, **inputs)
        reference = dict(inputs, position=bound.data['position'], velocity=bound.data['velocity'])
        expected = ports.commit(bound, mixed(reference, plan))
        start = ports.bind(plan, previous=independent, **inputs)
        free = dict(inputs, position=start.data['position'], velocity=start.data['velocity'])
        independent = ports.commit(start, mixed(free, plan))
        actual = _step(sim, device, level, plan.mode, enabled.sum())
        _clock(sim, number)
        for name, value in actual.items():
            assert_array_equal(value[~enabled], initial[name][~enabled])
            expected.data[name][~enabled] = initial[name][~enabled]
        previous = ports.StepState(plan, actual, committed=True)
        _check(previous, expected)
        _trajectory(actual, independent, enabled)
        assert_array_equal(actual['velocity'][enabled, 0], 0)
        assert_array_equal(actual['position'][enabled, 0], inputs['position'][enabled, 0])
        assert actual['area_multiplier'][-1, 0] != 0


@pytest.mark.parametrize('device', ['reference', 'sim'])
@pytest.mark.parametrize('mode', ['frame', 'batch'])
def test_history(level, device, mode):
    plan = replace(FRAME, mode=mode, warm_start=mode == 'frame')
    inputs = edges(7, np.float32)
    inputs['position'][:] = inputs['position'][0]
    inputs['acceleration'][:, 1, 2] = .5
    ids, rest, soft, mask = inputs['families']['distance']
    binding = batch.Binding(plan.node_id, inputs['position'][0], inputs['velocity'][0], inputs['inv_mass'][0],
                            ids, plan.distance, rest[0], soft[0])
    sim = _start(device, plan, inputs)
    previous = history = independent = old_history = None
    for number in (1, 2, 3):
        mask[1::2, 0] = number != 2
        step_pbd.set_activity(sim, distance=mask)
        bound = ports.bind(plan, previous=previous, **inputs)
        if mode == 'frame':
            reference = dict(inputs, position=bound.data['position'], velocity=bound.data['velocity'])
            result = frame(reference, plan, history)
        else:
            old = batch.initialize(binding, 7) if history is None else history
            result = batch.advance(old, .5, inputs['acceleration'], plan.iterations, constraint_valid=mask)
        expected = ports.commit(bound, result)
        start = ports.bind(plan, previous=independent, **inputs)
        if mode == 'frame':
            free = dict(inputs, position=start.data['position'], velocity=start.data['velocity'])
            trajectory = frame(free, plan, old_history)
            old_history = trajectory.history
        else:
            old = batch.initialize(binding, 7) if old_history is None else old_history
            trajectory = batch.advance(old, .5, inputs['acceleration'], plan.iterations, constraint_valid=mask)
            old_history = trajectory.state
        independent = ports.commit(start, trajectory)
        actual = _step(sim, device, level, mode, 7)
        _clock(sim, number)
        previous = ports.StepState(plan, actual, committed=True)
        _check(previous, expected)
        _trajectory(actual, independent, slice(None))
        if number > 1:
            assert actual['initial_multiplier'][0, 0] != 0
            assert_array_equal(actual['claimed_slot'][1::2, 0], -1)
        if mode == 'frame':
            history = result.history._replace(multiplier=actual['history_multiplier'])
        else:
            history = result.state._replace(multiplier=actual['history_multiplier'], position=actual['position'],
                                            velocity=actual['velocity'])


@pytest.mark.parametrize('device', ['reference', 'sim'])
@pytest.mark.parametrize('mode', ['distance', 'compliant'])
def test_single_call_two_steps(level, device, mode):
    plan = replace(FRAME, mode=mode, warm_start=False)
    inputs = edges(3, np.float32)
    inputs['families']['distance'][3][:] = False
    inputs['acceleration'][:, 1, 2] = 2
    sim = _start(device, plan, inputs)
    snapshot = step_pbd.read_state(sim)
    snapshot['position'].fill(99)
    actual = _step(sim, device, level, mode, 3, steps=2)
    _clock(sim, 2)
    _, rest, soft, mask = inputs['families']['distance']
    nodes = {name: value for name, value in inputs.items() if name != 'families'}
    args = dict(rest_length=rest, endpoints=plan.endpoints('distance'), constraint_valid=mask, iterations=2)
    for _ in range(2):
        bound = ports.bind(plan, **nodes, families=inputs['families'])
        if mode == 'distance':
            result = pbd_distance_step(**nodes, **args)
        else:
            result = pbd_compliant_step(**nodes, **args, compliance=soft, substeps=1)
        nodes.update(position=result.position, velocity=result.velocity)
    _check(ports.StepState(plan, actual, committed=True), ports.commit(bound, result))
    assert_array_equal(actual['position'][:, 1, 2], 1.5)
    assert_array_equal(actual['velocity'][:, 1, 2], 2)
