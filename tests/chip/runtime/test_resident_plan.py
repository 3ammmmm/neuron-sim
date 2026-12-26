"""A two-output history recurrence on the public, measured Trainium path.

Observe real blocking executions; snapshots leave HBM only after the final commit.

Real NEFFs with the same segment name but different stage constants.
"""

import json
from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from statistics import median
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, layout, loader, plan
from neuron_sim.runtime.accounting import Recorder
from neuron_sim.types import Binding
from tests.chip.solver.test_solve_cg import ENGINES, batch
from tests.runtime.fused.test_fused_constraint_solve import CASES as SOLVE_CASES, identical, problem
from tests.render.lighting.test_extension_resident_plan import solver
from tests.runtime.test_step_extension_behaviour import XML as RESIDENT_COMMIT_REUSE_XML
from tests.support import extension_case_runner
from tests.support.chip_probe import ENGINES as RESIDENT_CONTACT_ASSEMBLE_ENGINES, resources
from tests.contact.core import test_resident_contact_assemble_kernel as cases

pytestmark = pytest.mark.chip


class Executable:
    def __init__(self, kernel):
        from neuron_sim.runtime import device as _device

        self.kernel = kernel
        self.value = _device._compile(kernel)

    def cache(self, key, factory):
        assert key[1] == self.kernel.segment and key[-1] == self.kernel.G
        return self.value

    def __call__(self, state, events):
        from neuron_sim.runtime import device as _device

        _device._launch(self, state, self.kernel, events)


def measure(view, launches):
    from neuron_sim.runtime import device as _device
    from neuron_sim.runtime.fused import fused_constraint_solve as fused

    def run():
        events = _device._LaunchLog()
        for launch in launches:
            launch(view._data, events)
        assert events and all(event['executed'] == 'chip' and event['nenv'] == 128 for event in events)
        return len(events), sum(event['seconds'] for event in events) * 1e6

    count, _ = run()
    outputs = view.read(*fused.BINDING.writes)
    samples = [run() for _ in range(7)]
    assert all(number == count for number, _ in samples)
    return outputs, dict(launches=count, median_us=median(value for _, value in samples))


def benchmark(case):
    from neuron_sim.runtime import conv as _conv, device as _device
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.constraint.core.constraint_assemble import kernel as constraint_assemble
    from neuron_sim.solver.newton.solve_newton import kernel as solve_newton
    from neuron_sim.runtime.fused import fused_constraint_solve as fused

    model, full = problem(case, 1024)
    kernel = fused.build(model)
    compile_neff = _device._compile_neff
    stats = {}

    def observe(leaf, folder):
        result = compile_neff(leaf, folder)
        path, = Path(folder, 'sg00').glob('bir_debug.*after-coloring_allocator_sb*.json')
        artifact = json.loads(path.read_text())
        function, = artifact.get('nki_functions', {}).get('functions') or artifact['functions']
        counts = Counter(op['engine'] for block in function['blocks'] for op in block['instructions'])
        assert counts.keys() <= ENGINES.keys(), counts
        assert 0 < counts['DMA'] <= leaf.instructions['DMA']
        stats.update(instructions={name: counts[key] for key, name in ENGINES.items()},
                     live_peak=leaf.live_peak, allocated=leaf.sbuf_allocated, estimate=leaf.sbuf_estimate)
        return result

    with patch.object(_device, '_compile_neff', observe):
        combined = Executable(kernel)
    assert 0 < kernel.sbuf_allocated == stats['allocated'] <= _conv.CAPACITY
    assembly = Executable(constraint_assemble.build(model))
    if case[2] == 'solve_cg':
        from neuron_sim.runtime import resident_plan as _resident_plan
        from neuron_sim.solver.cg.solve_cg import kernel as solve_cg

        program = _resident_plan.build(model, solve_cg.build_resident(model))

        def solver(state, events):
            _device._resident_launch(program, state, events, None)
    else:
        solver = Executable(solve_newton.build(model))
    sizes = {}
    for size in (128, 1024):
        data = batch(full, size)
        expected, separate = measure(_testing.resident_view(model, data), [assembly, solver])
        actual, together = measure(_testing.resident_view(model, data), [combined])
        identical(expected, actual)
        assert separate['launches'] > together['launches'] == size // 128
        sizes[str(size)] = dict(separate=separate, fused=together, bitwise_equal=True)
    return dict(case=list(case), sizes=sizes, **stats)


@pytest.mark.parametrize('case', SOLVE_CASES)
def test_fused_matches_separate(case):
    """fused_constraint_solve as its own launch, bitwise against assembly then solve, at 128 and 1024 rows."""
    result = benchmark(case)
    assert set(result['sizes']) == {'128', '1024'}
    assert all(row['bitwise_equal'] for row in result['sizes'].values())


FIELDS = ('recent', 'memory')
BINDING = Binding('paired_history', FIELDS, FIELDS)


def _history(model, G=1):
    from neuron_sim.runtime import resident_plan as resident

    inputs = dict(zip(('qacc_smooth', 'memory'), FIELDS, strict=True))
    outputs = {'qacc': 'total', 'qfrc_constraint': 'partial'}
    return resident.Plan({name: name for name in FIELDS}, {'total': 'recent', 'partial': 'memory'}, (
        resident.Stage('pair', solver(model, G), inputs, outputs),
    ), {'recent': 'total', 'memory': 'partial'})


def _unexpected(*args, **kwargs):
    pytest.fail('expected resident plan')


EXTENSION = plan.StepExtension(BINDING, 'pre_step', tuple(
    layout.FieldSpec(name, ('nv',), 'real', 'pre_step', name) for name in FIELDS
), implementation=plan.Implementation(BINDING, _unexpected, _unexpected, _history))


def _check(sim, expected, recycled=None):
    data = sim._data
    program = launcher._resident_kernel(sim._model, data, BINDING)
    storage = data.workspaces[id(program)][1]
    actual = sim.read(*FIELDS)
    handles = set()
    next_buffers = {}
    full, rows = divmod(data.nenv, 128)
    for name, value in expected.items():
        np.testing.assert_array_equal(actual[name], value)
        buffers = storage[program.slots[program.commits[name]]]
        for tensor in [*data.tensors[name], *buffers]:
            assert tensor is not None and id(tensor.tensor_ref) not in handles
            handles.add(id(tensor.tensor_ref))
        if recycled is not None:
            for tensor, previous in zip(buffers, recycled[name], strict=True):
                assert tensor.tensor_ref is previous
        next_buffers[name] = [tensor.tensor_ref for tensor in data.tensors[name][:full] + buffers[full:]]
        if rows:
            np.testing.assert_array_equal(data.tensors[name][-1].numpy()[rows:], data.spare['reset'][name][0, 0])
    return next_buffers


def _fail_late(sim, nenv, failure):
    from neuron_sim.runtime import device as _device

    program = launcher._resident_kernel(sim._model, sim._data, BINDING)
    before = {name: [(tensor.tensor_ref, tensor.numpy().copy()) for tensor in sim._data.tensors[name]]
              for name in FIELDS}
    _, session = _device._runtime()
    execute = type(session).execute
    remaining = len(program.steps) * len(before['recent'])
    if failure == 'splice':
        remaining += len(program.commits)

    def fail(runtime, *args, **kwargs):
        nonlocal remaining
        remaining -= 1
        if not remaining:
            raise RuntimeError('last batch failed')
        return execute(runtime, *args, **kwargs)

    with patch.object(type(session), 'execute', fail), pytest.raises(RuntimeError, match='last batch failed'):
        extension_case_runner.measure(sim, nenv, [BINDING.segment])
    assert launcher.last_run() is None
    for name, snapshots in before.items():
        for (handle, value), tensor in zip(snapshots, sim._data.tensors[name], strict=True):
            assert tensor.tensor_ref is handle
            np.testing.assert_array_equal(tensor.numpy(), value)


@pytest.mark.parametrize(('nenv', 'failure'), [(size, False) for size in (1, 127, 128, 129, 255, 256, 257)] + [
    (257, True)])
def test_publish(nenv, failure, monkeypatch):
    monkeypatch.setattr(launcher, '_recorder', None)
    index = np.arange(nenv, dtype=np.float32)[:, None]
    expected = dict(recent=index + 3, memory=2 * index - 7)
    case = dict(source=RESIDENT_COMMIT_REUSE_XML, nenv=nenv, extensions=(EXTENSION,), initial=expected,
                inputs={'qvel': index / 8})
    sim, _ = extension_case_runner.warm_up(case)
    _check(sim, _next(expected))
    sim.reset()
    sim.write(**case['inputs'])
    recycled = _check(sim, expected)
    for frame in range(3):
        if failure and frame in (1, 2):
            _fail_late(sim, nenv, 'compute' if frame == 1 else 'splice')
            _check(sim, expected)
        sample = extension_case_runner.measure(sim, nenv, [BINDING.segment])
        assert sample['accounting']['host_copies'] == 0
        assert 'cores' not in sample['accounting']
        allocation = sim._recorder.allocation_report()['segments'][BINDING.segment]
        assert allocation['calls'] == sample['accounting']['segments'][BINDING.segment]['calls']
        assert allocation['sbuf_allocated'] is not None
        expected = _next(expected)
        recycled = _check(sim, expected, recycled)


def _next(state):
    partial = state['recent'] + state['memory']
    return dict(recent=state['recent'] + partial, memory=partial)


@pytest.fixture
def compilation(monkeypatch):
    from neuron_sim.runtime import device as _device

    compile_neff = _device._compile_neff

    def observe(kernel, folder):
        result = compile_neff(kernel, folder)
        with patch.dict(RESIDENT_CONTACT_ASSEMBLE_ENGINES, Unassigned='Unassigned'):
            stats = resources(Path(folder))
        assert stats['sbuf_bytes_per_partition'] == kernel.sbuf_allocated <= 212984
        return result

    monkeypatch.setattr(_device, '_compile_neff', observe)


@contextmanager
def trace():
    from neuron_sim.runtime import device as _device
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble

    runtime, session = _device._runtime()
    execute = type(session).execute
    calls = []

    def forbidden(*args, **kwargs):
        raise AssertionError('intermediate host transfer or assembly')

    def record(*args, **kwargs):
        if not calls:
            guard.setattr(np, 'concatenate', forbidden)
        calls.append(True)
        return execute(*args, **kwargs)

    with pytest.MonkeyPatch.context() as guard:
        guard.setattr(type(session), 'execute', record)
        guard.setattr(runtime.NrtpyTensor, 'numpy', forbidden)
        guard.setattr(_device, 'read_field', forbidden)
        guard.setattr(contact_assemble, '_run', forbidden)
        yield calls


def standalone(model, history):
    from neuron_sim.runtime import device as _device

    device = _device.upload(model, history[0])
    snapshots, launches = [], []
    for index, data in enumerate(history):
        if index:
            _device.write(device, 'geom_xpos', np.arange(data.nenv), data.geom_xpos, Recorder())
        with trace() as calls:
            device, report = _device.run_segment(model, device, 'contact_assemble')
        assert len(calls) == len(report['launches']) == (data.nenv + 127) // 128
        launches.extend(report['launches'])
        snapshots.append({key: _device.read_field(device, key) for key in cases.WRITES})
    return snapshots, launches


def nested(model, data):
    from neuron_sim.runtime import device as _device, resident_plan as _resident_plan

    device = _device.upload(model, data)
    plan = cases.nested(model)
    bound = _resident_plan.bind(model, device, plan)
    with trace() as calls:
        launches = bound.run()
    assert len(calls) == len(launches) == 10
    assert [(item['path'], item['batch']) for item in launches] == [
        (step.path, batch) for step in bound.program.steps for batch in range(2)]
    snapshots = []
    for index in range(3):
        snapshots.append({key: np.concatenate([tensor.numpy() for tensor in bound.tensors(f'{key}_{index}')])
                          [:data.nenv] for key in cases.WRITES})
    snapshots.append({key: _device.read_field(device, key) for key in cases.WRITES})
    return snapshots, launches


@pytest.mark.usefixtures('compilation')
@pytest.mark.parametrize('name', cases.MODELS)
@pytest.mark.parametrize('case', cases.CASES)
def test_resident(name, case):
    model = cases.scene(name)[1]
    history = cases.frames(name, case)
    snapshots, launches = nested(model, history[0]) if case == 'nested' else standalone(model, history)
    cases.verify(name, history, snapshots)


@pytest.mark.usefixtures('compilation')
def test_no_candidates():
    model = cases.scene('pendula')[1]
    history = cases.frames('pendula', 'empty')
    snapshots, launches = standalone(model, history)
    assert launches[0]['kernel'] == 'clear_ncon'
    np.testing.assert_array_equal(snapshots[0]['ncon'], 0)
    for key in ('flags', 'overflow_count'):
        np.testing.assert_array_equal(snapshots[0][key], getattr(history[0], key))


XML = '''<mujoco><option timestep="0.5"/><worldbody><body><joint type="slide"/>
         <geom size=".1"/></body></worldbody></mujoco>'''


def stages(model):
    from neuron_sim.rigid.integrators import rk4_smooth_stage as _rk4_smooth_stage
    from neuron_sim.runtime.resident_plan import Plan, Stage, Tensor

    full = replace(model, opt=replace(model.opt, timestep=1.0))
    ports = dict(qpos='qpos', qvel='qvel', time='time', position_rate='qvel', previous_qacc='qacc')
    state = ('qpos', 'qvel', 'time')
    fields = {name: name for name in (*state, 'qacc')}
    rates = dict(position_rate='qvel', previous_qacc='qacc')

    def leaf(current):
        return current.cache('resident_test_leaf', lambda: _rk4_smooth_stage._state_kernel(
            current, 1, current.opt.timestep))

    child = Plan({**fields, 'rate': Tensor((1,))}, {name + '_out': name for name in state}, (
        Stage('advance', leaf, dict(ports, position_rate='rate'), {name: name + '_out' for name in state},
              auxiliary=rates),), {name: name + '_out' for name in state})
    values = {name + suffix: name for name in state for suffix in ('A', 'B', 'C')}

    def call(suffix, velocity, rate, acceleration, current=None):
        inputs = dict(qpos='qpos', qvel=velocity, time='time', rate=rate, qacc=acceleration)
        return Stage(suffix, child, inputs, {name: name + suffix for name in state}, current)

    return Plan(fields, values, (call('A', 'qvel', 'qvel', 'qacc'), call('B', 'qvelA', 'qvel', 'qacc', full),
                                 call('C', 'qvel', 'qvelA', 'qvelB')),
                {name: name + 'C' for name in state}, {'timeA': 'clock', 'timeB': 'clock'})


@pytest.fixture(scope='module')
def resident():
    from neuron_sim.runtime import device as _device
    from neuron_sim.runtime.resident_plan import bind

    model = loader.put_model(mujoco.MjModel.from_xml_string(XML))
    host = loader.make_data(model, 131, np.float32)
    host.qvel[:, 0] = np.arange(131) - 50
    host.qpos[:, 0] = np.arange(131) + 3
    host.qacc[:, 0] = np.arange(131) % 7 + 1
    data = _device.upload(model, host)
    _, session = _device._runtime()
    allocate = type(session).allocate_tensor
    allocations = []

    def record(runtime, *args, **kwargs):
        tensor = allocate(runtime, *args, **kwargs)
        allocations.append((kwargs['name'], kwargs['size']))
        return tensor

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(type(session), 'allocate_tensor', record)
        bound = bind(model, data, stages(model))
    assert sorted(allocations) == sorted((name, 512) for name in bound.storage for _ in range(2))
    return bound


def rows(tensors):
    return np.concatenate([tensor.numpy() for tensor in tensors])[:131]


def check_step(bound):
    initial = bound.data.tensors['qvel']
    velocity = rows(initial)
    position = rows(bound.data.tensors['qpos'])
    acceleration = rows(bound.data.tensors['qacc'])
    clock = rows(bound.data.tensors['time'])
    launches = bound.run()
    first = velocity + .5 * acceleration
    second = first + acceleration
    np.testing.assert_array_equal(rows(initial), velocity)
    np.testing.assert_array_equal(rows(bound.tensors('qvelA')), first)
    np.testing.assert_array_equal(rows(bound.tensors('qvelB')), second)
    np.testing.assert_array_equal(rows(bound.data.tensors['qvel']), velocity + .5 * second)
    np.testing.assert_array_equal(rows(bound.data.tensors['qpos']), position + .5 * first)
    np.testing.assert_array_equal(rows(bound.data.tensors['time']), clock + .5)
    np.testing.assert_array_equal(rows(bound.data.tensors['qacc']), acceleration)
    return launches


def test_simultaneous_versions(resident):
    events = check_step(resident)
    assert [(item['path'], item['batch']) for item in events] == [
        (stage + '/advance', batch) for stage in 'ABC' for batch in range(2)]


def test_device_slots_and_reuse(resident):
    assert resident.tensors('timeA') is resident.tensors('timeB')
    refs = [tensor.tensor_ref for tensors in resident.storage.values() for tensor in tensors]
    assert len({id(ref) for ref in refs}) == len(refs) == 16
    clock = rows(resident.data.tensors['time'])
    check_step(resident)
    np.testing.assert_array_equal(rows(resident.tensors('timeB')), clock + 1)


def test_commit_rotates_and_repeats(resident):
    original = resident.data.tensors['qvel']
    final = resident.tensors('qvelC')
    check_step(resident)
    assert resident.data.tensors['qvel'] is final
    check_step(resident)
    assert resident.data.tensors['qvel'] is original


def test_warm_launch_no_transfers(resident, monkeypatch):
    from neuron_sim.runtime import device as _device

    runtime, session = _device._runtime()

    def forbidden(*args, **kwargs):
        pytest.fail('unexpected transfer, allocation or compilation')

    velocity = rows(resident.data.tensors['qvel'])
    acceleration = rows(resident.data.tensors['qacc'])
    with monkeypatch.context() as patch:
        patch.setattr(_device, '_compile', forbidden)
        for method in ('numpy', 'from_numpy', 'write_from_numpy'):
            patch.setattr(runtime.NrtpyTensor, method, forbidden)
        for method in ('allocate_tensor', 'tensor_read', 'tensor_write', 'tensor_read_to_pybuffer',
                       'tensor_write_from_pybuffer'):
            patch.setattr(type(session), method, forbidden)
        samples = []
        for _ in range(10):
            samples.extend(item['seconds'] for item in resident.run())
            velocity = velocity + .5 * ((velocity + .5 * acceleration) + acceleration)
    assert len(samples) == 60
    np.testing.assert_array_equal(rows(resident.data.tensors['qvel']), velocity)


def test_failed_last_batch_does_not_publish(resident, monkeypatch):
    from neuron_sim.runtime import device as _device

    _, session = _device._runtime()
    execute = type(session).execute
    completed = []
    before = {name: rows(resident.data.tensors[name]) for name in resident.program.commits}

    def interrupted(runtime, *args):
        if len(completed) == 5:
            raise RuntimeError('interrupted last batch')
        completed.append(execute(runtime, *args))

    with monkeypatch.context() as patch:
        patch.setattr(type(session), 'execute', interrupted)
        with pytest.raises(RuntimeError, match='interrupted last batch'):
            resident.run()
    for name, expected in before.items():
        np.testing.assert_array_equal(rows(resident.data.tensors[name]), expected)
    check_step(resident)


def test_neff_rejects_wrong_auxiliary_size_before_launch(resident, monkeypatch):
    from neuron_sim.runtime import device as _device
    from neuron_sim.rigid.integrators.rk4_stage_time import kernel as _rk4_stage_time
    from neuron_sim.runtime.resident_plan import Plan, Stage, Tensor, bind

    model = resident.program.steps[0].model
    wrong = Tensor((2,))
    stage = Stage('clock', _rk4_stage_time.build(model, stage=3), {'time': 'time'}, {'stage_time': 'temp'},
                  auxiliary={'stage_time': wrong})
    plan = Plan({'time': 'time'}, {'temp': wrong}, (stage,), {})
    _, session = _device._runtime()
    monkeypatch.setattr(type(session), 'execute', lambda *_: pytest.fail('illegal launch'))
    with pytest.raises(ValueError, match='1024.*512'):
        bind(model, resident.data, plan)
