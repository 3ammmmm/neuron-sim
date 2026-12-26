"""Public trn dispatch versus three separately launched state kernels."""

from collections import Counter
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader
from tests.support.chip_probe import resources
from tests.chip.runtime.test_resident_plan import XML, stages
from tests.support.segment_chip_measure import metrics

pytestmark = pytest.mark.chip

SEGMENT = 'integrate_rk4'
STATE = ('qpos', 'qvel', 'time')
TOLS = metrics.Tolerances.load()


def forbidden(*args, **kwargs):
    pytest.fail('unexpected host access, allocation or build')


@pytest.fixture(scope='module')
def setup():
    from neuron_sim.runtime import device as _device, resident_plan as _resident_plan
    from neuron_sim.rigid.integrators.integrate_rk4 import kernel as integrate_rk4
    model = loader.put_model(mujoco.MjModel.from_xml_string(XML))
    builds, plans = [], []
    compile_neff = _device._compile_neff

    def measure(kernel, folder):
        result = compile_neff(kernel, folder)
        stats = resources(Path(folder))
        assert stats['sbuf_bytes_per_partition'] == kernel.sbuf_allocated > 0
        builds.append((kernel, stats))
        return result

    def build(current, G):
        assert G == 1
        plan = stages(current)
        plans.append(plan)
        return replace(plan, values=dict(plan.values, qvelA=_resident_plan.Tensor((1,))))

    with patch.object(integrate_rk4, 'build_resident', build, create=True), \
            patch.object(integrate_rk4, 'build', forbidden), patch.object(_device, '_compile_neff', measure):
        yield model, builds, plans


def state(model, size, offset=0):
    from neuron_sim.runtime import device as _device
    host = loader.make_data(model, size, np.float32)
    index = np.arange(size)
    host.qpos[:, 0] = index + offset
    host.qvel[:, 0] = index - 17 - offset
    host.qacc[:, 0] = index % 5 + 1
    return _device.upload(model, host)


def read(data):
    from neuron_sim.runtime import device as _device
    return {name: _device.read_field(data, name) for name in (*STATE, 'qacc')}


def check(data, before, independent=None):
    velocity = before['qvel']
    first = velocity + .5 * before['qacc']
    second = first + before['qacc']
    expected = dict(qpos=before['qpos'] + .5 * first, qvel=velocity + .5 * second, time=before['time'] + .5)
    actual = read(data)
    np.testing.assert_array_equal(actual['qacc'], before['qacc'])
    for name in STATE:
        floor, tol = TOLS.lookup(SEGMENT, name, 'chip')
        for want in [expected[name]] + ([] if independent is None else [independent[name]]):
            result = metrics.check_array(name, actual[name], want, floor, tol, 'float32')
            assert result.ok, result.line()
            np.testing.assert_array_equal(actual[name], want)


def run(model, data):
    assert launcher.run_segment(model, data, SEGMENT, device='trn') is data
    return launcher.last_run()


def standalone(model, data):
    from neuron_sim.runtime import device as _device
    from neuron_sim.rigid.integrators import rk4_smooth_stage as _rk4_smooth_stage
    full = model.cache('standalone_full', lambda: replace(model, opt=replace(model.opt, timestep=1.0)))
    logs = []

    def advance(current, velocity, rate, acceleration):
        kernel = current.cache('standalone_leaf', lambda: _rk4_smooth_stage._state_kernel(
            current, 1, current.opt.timestep))
        fields = dict(data.fields, position_rate=data.fields['qvel'], previous_qacc=data.fields['qacc'])
        tensors = dict(data.tensors, qvel=velocity, position_rate=rate, previous_qacc=acceleration)
        for name in STATE:
            tensors[name] = list(tensors[name])
        scratch = _device.DeviceData(data.nenv, data.dtype, fields, tensors, {})
        _device._launch(current, scratch, kernel, logs)
        return scratch

    velocity, acceleration = data.tensors['qvel'], data.tensors['qacc']
    first = advance(model, velocity, velocity, acceleration).tensors['qvel']
    second = advance(full, first, velocity, acceleration).tensors['qvel']
    final = advance(model, velocity, first, second)
    assert len(logs) == 3 * len(velocity)
    return read(final)


@pytest.mark.parametrize('size', [1, 128, 129])
def test_independent_leaves(setup, size):
    model, _, _ = setup
    data = state(model, size)
    before = read(data)
    expected = standalone(model, data)
    run(model, data)
    check(data, before, expected)


@pytest.mark.parametrize('size', [128, 129])
def test_warm_trace(setup, size, monkeypatch):
    from neuron_sim.runtime import device as _device
    model, builds, plans = setup
    data = state(model, size)
    warm = run(model, data)
    assert len(plans) == 1
    before = read(data)
    runtime, session = _device._runtime()
    execute = type(session).execute
    calls = []

    def observe(instance, ref, inputs, outputs):
        result = execute(instance, ref, inputs, outputs)
        calls.append(ref)
        return result

    with monkeypatch.context() as guard:
        guard.setattr(type(session), 'execute', observe)
        guard.setattr(_device, '_compile', forbidden)
        for method in ('numpy', 'from_numpy', 'write_from_numpy'):
            guard.setattr(runtime.NrtpyTensor, method, forbidden)
        for method in ('allocate_tensor', 'tensor_read', 'tensor_write', 'tensor_read_to_pybuffer',
                       'tensor_write_from_pybuffer'):
            guard.setattr(type(session), method, forbidden)
        report = run(model, data)
    check(data, before)
    assert report['bytes_in'] == report['uploads'] == 0
    logs = report['launches']
    batches = [128] if size == 128 else [128, 1]
    assert [(item['path'], item['batch'], item['nenv']) for item in logs] == [
        (stage + '/advance', batch, rows) for stage in 'ABC' for batch, rows in enumerate(batches)]
    assert len(calls) == len(logs)
    assert calls[0] is not calls[len(batches)]
    ids = [item['build_id'] for item in logs]
    assert ids == [item['build_id'] for item in warm['launches']]
    assert len(set(ids)) == 2
    totals = Counter()
    for index, (item, allocation) in enumerate(zip(logs, _device.last_allocations(), strict=True)):
        stage = index // len(batches)
        assert (calls[index] is calls[0]) == (ids[index] == ids[0]) == (stage != 1)
        effective = plans[0].steps[stage].model or model
        kernel = effective._tables['resident_test_leaf']
        stats, = [stats for built, stats in builds if built is kernel]
        assert item['kernel'] == kernel.segment and item['executed'] == 'chip' and item['seconds'] > 0
        assert item['instructions'] == kernel.instructions and item['sbuf_peak'] == kernel.sbuf_peak
        assert allocation == dict(kernel=kernel.segment, nenv=item['nenv'],
                                  sbuf_allocated=stats['sbuf_bytes_per_partition'])
        totals.update(kernel.instructions)
    assert report['instructions'] == totals and report['sbuf_peak'] == max(item['sbuf_peak'] for item in logs)


@pytest.mark.parametrize('size', [1, 128, 129])
def test_interleaved_instances(setup, size):
    model, builds, plans = setup
    left, right = state(model, size), state(model, size, 37)
    run(model, left)
    count = len(builds)
    for data in (right, left, right, left):
        before = read(data)
        run(model, data)
        check(data, before)
    assert len(builds) == count and len(plans) == 1


@pytest.mark.parametrize('size', [128, 129])
def test_late_failure(setup, size, monkeypatch):
    from neuron_sim.runtime import device as _device
    model, _, _ = setup
    data = state(model, size)
    run(model, data)
    before = read(data)
    runtime = type(_device._runtime()[1])
    execute = runtime.execute
    completed = []
    count = 3 * len(data.tensors['time']) - 1

    def fail_last(*args):
        if len(completed) == count:
            raise RuntimeError('last batch')
        completed.append(execute(*args))

    with monkeypatch.context() as guard:
        guard.setattr(runtime, 'execute', fail_last)
        with pytest.raises(RuntimeError, match='last batch'):
            run(model, data)
    assert len(_device.last_allocations()) == count and launcher.last_run() is None
    for name, value in read(data).items():
        np.testing.assert_array_equal(value, before[name])
    run(model, data)
    check(data, before)


def test_schedule(setup, monkeypatch):
    from neuron_sim.rigid.core.kinematics import kernel as kinematics
    from neuron_sim.runtime import conv as _conv, device as _device

    model, _, _ = setup
    data = state(model, 129)
    monkeypatch.setattr(kinematics, 'build', lambda model, G: _conv.Schedule((SEGMENT, SEGMENT)))
    launcher.run_segment(model, data, 'kinematics', device='trn')
    assert len(launcher.last_run()['launches']) == len(_device.last_allocations()) == 12
    np.testing.assert_array_equal(_device.read_field(data, 'time'), 1.)


def test_mixed_resources(setup, monkeypatch):
    from neuron_sim.runtime import device as _device, resident_plan as _resident_plan
    from neuron_sim.rigid.integrators.rk4_stage_time import kernel as _rk4_stage_time
    from neuron_sim.rigid.integrators.integrate_rk4 import kernel as integrate_rk4
    model, builds, _ = setup
    data = state(model, 129)
    clock = _rk4_stage_time.build(model, stage=3)

    def mixed(current, G):
        plan = stages(current)
        stage = _resident_plan.Stage('clock', clock, {'time': 'timeC'}, {'stage_time': 'final'},
                                     auxiliary={'stage_time': 'time'})
        return replace(plan, values=dict(plan.values, final='time'), steps=(*plan.steps, stage),
                       outputs=dict(plan.outputs, time='final'))

    monkeypatch.setattr(integrate_rk4, 'build_resident', mixed)
    for expected in (1., 2.):
        report = run(model, data)
        np.testing.assert_array_equal(_device.read_field(data, 'time'), expected)
        stats, = [stats for kernel, stats in builds if kernel is clock]
        assert [entry['sbuf_allocated'] for entry in _device.last_allocations()] == [32] * 6 + [
            stats['sbuf_bytes_per_partition']] * 2
        assert [entry['kernel'] for entry in report['launches']] == ['rk4_stage_state'] * 6 + [clock.segment] * 2
        assert report['launches'][-1]['instructions'] == clock.instructions
        assert report['sbuf_peak'] > clock.sbuf_peak == report['launches'][-1]['sbuf_peak']


def test_local_plan_rejected(monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.rigid.integrators.integrate_rk4 import kernel as integrate_rk4
    model = loader.put_model(mujoco.MjModel.from_xml_string(XML))
    monkeypatch.delattr(integrate_rk4, 'build_resident', raising=False)
    monkeypatch.setattr(integrate_rk4, 'build', lambda model, G: _conv.LocalPlan(forbidden))
    with pytest.raises(launcher.MissingSegment, match='LocalPlan'):
        run(model, state(model, 1))
