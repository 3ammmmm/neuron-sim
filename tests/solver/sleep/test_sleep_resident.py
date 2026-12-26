"""Exercise resident handle rotation with real sleep kernels at both CPU levels.
"""

from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.solver.sleep import step_sleep
from neuron_sim.runtime.flags import bit
from neuron_sim.sim import Sim
from tests.support.chip_probe import resources
from tests.solver.sleep.test_step_sleep_behaviour import DT, PARAMS, XML


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, tmp_path_factory):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from tests.support import compiled as compiled_support
    from tests.support import kernel_contract_checks as _testing

    if request.param == 'nki':
        def simulate(kernel, args):
            with _testing.simulator_only():
                return kernel.simulate_batch(*args)

        return simulate

    compile_trn2 = compiled_support.namespace()['compile_trn2']

    def compiled(kernel, args):
        folder = tmp_path_factory.mktemp('sleep_resident')
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        stats = resources(folder)
        assert neff and stats['neff_bytes'] > 0
        assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
        assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        assert stats['instructions']['DMA'] == kernel.instructions['DMA'] == len(args) + len(outputs)
        return outputs

    return compiled


def _tensor(array):
    return SimpleNamespace(shape=array.shape, dtype=array.dtype, tensor_ref=array, numpy=lambda: array)


def _batches(value):
    from neuron_sim.runtime import device as _device
    for start in range(0, len(value), 128):
        rows = np.arange(start, start + 128)
        rows[rows >= len(value)] = 0
        yield value[rows].astype(_device._physical_dtype(value.dtype), copy=False)


def _bind(sim, launch, patch):
    from neuron_sim.runtime import device as _device
    from neuron_sim.runtime import resident_plan as resident
    from neuron_sim.solver.sleep import sleep_resident

    data = _device.DeviceData(sim._data.nenv, np.float32, {}, {}, {})
    for field, value in step_sleep.read(sim).items():
        name = 'sleep_' + field
        data.fields[name] = value.shape[1:], value.dtype
        data.tensors[name] = [_tensor(batch) for batch in _batches(value)]

    def execute(kernel, inputs, outputs):
        args = tuple(inputs[name].reshape(shape) for name, shape in zip(kernel.input_names, kernel.shapes, strict=True))
        result = launch(kernel, args)
        for name, value in zip(kernel.writes, result, strict=True):
            target = outputs[name]
            assert target.dtype == value.dtype
            target[:] = value.reshape(target.shape)

    def compile_leaf(leaf, specs):
        return (SimpleNamespace(model_ref=leaf.kernel), {name: name for name in leaf.kernel.input_names},
                {name: name for name in leaf.kernel.writes})

    session = SimpleNamespace(execute=execute)
    patch.setattr(_device, '_runtime', lambda: (None, session))
    patch.setattr(resident, '_compile', compile_leaf)
    patch.setattr(resident, '_allocate', lambda name, spec: _tensor(np.empty((128, *spec.shape), spec.dtype)))
    return sleep_resident.bind(sim._model, data)


def _sim(count):
    sim = Sim(XML, count, 'reference', np.float32)
    labels = np.array([0, 1, 0, 1, 0, 1])
    timers = ((np.arange(count)[:, None] + labels) % 4).astype(np.float32) * DT
    timers[:, 2] += DT
    edges = np.array([[2, 4], [3, 5], [0, 2], [1, 3]], np.int32)
    step_sleep.enable(sim, nbody=6, nedge=4, **PARAMS, quiet_time=timers,
                      edges=np.broadcast_to(edges, (count, 4, 2)), valid=np.ones((count, 4), bool),
                      inv_mass=np.full((count, 6), 0.5, np.float32),
                      inv_inertia=np.broadcast_to(np.eye(3, dtype=np.float32), (count, 6, 3, 3)))
    return sim


def _step(sim, bound, **updates):
    from neuron_sim.runtime import device as _device
    step_sleep.write(sim, **updates)
    for field, value in updates.items():
        for tensor, batch in zip(bound.data.tensors['sleep_' + field], _batches(value), strict=True):
            tensor.tensor_ref[:] = batch
    old = bound.data.tensors.copy()
    launches = bound.run()
    assert [item['batch'] for item in launches] == list(range(bound.batches))
    for name, version in bound.program.commits.items():
        assert bound.tensors(version) is old[name] and bound.data.tensors[name] is not old[name]
    sim.step()
    expected = step_sleep.read(sim)
    actual = {field: _device.read_field(bound.data, 'sleep_' + field) for field in expected}
    for field, value in expected.items():
        equal(actual[field], value, strict=True, err_msg=field)
    return actual


@pytest.fixture(scope='module')
def frames(launch):
    sim = _sim(7)
    with pytest.MonkeyPatch.context() as patch:
        bound = _bind(sim, launch, patch)
        result = [_step(sim, bound) for _ in range(4)]
        valid = np.ones((7, 4), bool)
        valid[1, 3] = False
        request = np.zeros((7, 6), bool)
        request[1, 5] = request[3, 0] = True
        force = np.zeros((7, 6, 6), np.float32)
        force[[0, 2], 4, 0] = 8
        result.append(_step(sim, bound, valid=valid, wake_request=request, xfrc_applied=force))
        valid.fill(True)
        request[1, 5] = False
        request[4:6, 1] = True
        force[0] = 0
        force[4, 1, 0] = 8
        flags = np.zeros(7, np.int32)
        flags[4] = 1 << bit('BAD_STATE')
        result.append(_step(sim, bound, valid=valid, wake_request=request, xfrc_applied=force,
                            flags=flags, reset=np.arange(7) == 5))
        result.append(_step(sim, bound, flags=np.zeros_like(flags)))
        result.append(_step(sim, bound))
        return result


@pytest.mark.parametrize('index', range(4))
def test_asynchronous_sleep(frames, index):
    labels = np.array([0, 1, 0, 1, 0, 1])
    ticks = (np.arange(7)[:, None] + labels) % 4 + index + 1
    equal(frames[index]['quiet_time'], np.minimum(ticks * DT, PARAMS['sleep_duration']))
    equal(frames[index]['sleeping'], ticks >= 4)
    equal(frames[index]['active'], ticks < 4)
    equal(frames[index]['first_awake'], False)
    equal(frames[index]['body_island'], np.broadcast_to(labels, (7, 6)))


def test_first_advance(frames):
    frame = frames[4]
    for field in ('active', 'wake', 'first_awake'):
        equal(frame[field][0], [True, False, True, False, True, False])
    equal(frame['qvel'][0, :, 0], [0, 0, 0, 0, 4 * DT, 0])
    equal(frame['xpos'][0, 4, 0], 4 * DT**2)
    equal(frame['solver_seed'][0], 0)


def test_split_rejoin(frames):
    equal(frames[4]['body_island'][1], [0, 1, 0, 2, 0, 2])
    equal(frames[4]['active'][1], [False, False, False, True, False, True])
    equal(frames[5]['first_awake'][1], [False, True, False, False, False, False])
    equal(frames[5]['nisland'][1], 2)


def test_single_force(frames):
    equal(frames[4]['xfrc_applied'], 0)
    equal(frames[5]['solver_seed'][0, 4, 0], 4)
    equal(frames[5]['wake'][0], False)
    equal(frames[6]['xpos'][0, 4, 0], 12 * DT**2)


def test_consecutive_force(frames):
    equal(frames[5]['qvel'][2, 4, 0], 8 * DT)
    equal(frames[5]['first_awake'][2], False)
    equal(frames[5]['solver_seed'][2], 0)
    equal(frames[6]['qvel'][2, 4, 0], 8 * DT)


def test_consecutive_request(frames):
    equal(frames[4]['wake_request'], False)
    equal(frames[5]['wake'][3], [True, False, True, False, True, False])
    equal(frames[5]['first_awake'][3], False)
    equal([frame['quiet_time'][3, 2] for frame in frames[4:]], [0, 0, DT, 2 * DT])


def test_pending_retry(frames):
    assert frames[5]['wake_request'][4, 1]
    equal(frames[5]['xfrc_applied'][4, 1, 0], 8)
    equal(frames[5]['sleeping'][4], True)
    assert frames[6]['first_awake'][4, 5]
    equal(frames[6]['wake_request'], False)
    equal(frames[6]['xfrc_applied'], 0)
    equal(frames[7]['xpos'][4, 1, 0], 8 * DT**2)


def test_reset_claim(frames):
    equal(frames[5]['reset'], False)
    equal(frames[5]['wake_request'][5], False)
    equal(frames[5]['active'][5], False)
    equal(frames[6]['quiet_time'][5], DT)


def test_unaffected_environment(frames):
    for frame in frames[3:]:
        equal(frame['active'][6], False)
        equal(frame['quiet_time'][6], PARAMS['sleep_duration'])


@pytest.mark.parametrize('count', [1, 129])
def test_batch_tail(launch, monkeypatch, count):
    sim = _sim(count)
    bound = _bind(sim, launch, monkeypatch)
    request = np.zeros((count, 6), bool)
    request[-1, 5] = True
    frame = _step(sim, bound, sleeping=np.ones_like(request), wake_request=request)
    equal(frame['first_awake'][:-1], False)
    equal(frame['first_awake'][-1], [False, True, False, True, False, True])


def test_failed_tail_preserves_events(launch, monkeypatch):
    from neuron_sim.runtime import device as _device
    sim = _sim(129)
    request = np.ones((129, 6), bool)
    step_sleep.write(sim, wake_request=request)
    calls = []

    def fail_second(kernel, args):
        calls.append(kernel.segment)
        if len(calls) == 2:
            raise RuntimeError('tail launch failed')
        return launch(kernel, args)

    bound = _bind(sim, fail_second, monkeypatch)
    old = bound.data.tensors.copy()
    with pytest.raises(RuntimeError, match='tail launch failed'):
        bound.run()
    assert calls == ['step_sleep', 'step_sleep']
    assert not bound.data.written
    assert all(bound.data.tensors[name] is tensors for name, tensors in old.items())
    equal(_device.read_field(bound.data, 'sleep_wake_request'), request)
    equal(_device.read_field(bound.data, 'sleep_quiet_time'), step_sleep.read(sim)['quiet_time'])


@pytest.mark.simulator
def test_optional_ports_without_host_builder(launch, monkeypatch):
    sim = Sim(XML)
    step_sleep.enable(sim, nbody=2, nsupport=1, nattachment=1, **PARAMS)
    expected = step_sleep.build(sim._model)
    with monkeypatch.context() as patch:
        patch.delattr(step_sleep, 'build')
        bound = _bind(sim, launch, patch)
        leaf, = bound.program.steps
        assert leaf.kernel.input_names == expected.input_names
        assert leaf.kernel.shapes == expected.shapes
        assert leaf.kernel.dtypes == expected.dtypes
        assert 'sleep_edges' not in leaf.inputs and 'sleep_attachments' in leaf.inputs
        frame = _step(sim, bound)
        equal(frame['quiet_time'], DT)


@pytest.mark.simulator
def test_extension_ports(launch, monkeypatch):
    from neuron_sim.solver.sleep import sleep_resident

    sim = Sim(XML)
    with pytest.raises(ValueError, match='not enabled'):
        sleep_resident.build(sim._model)
    step_sleep.enable(sim, nbody=2, **PARAMS)
    bound = _bind(sim, launch, monkeypatch)
    program = bound.program
    leaf, = program.steps
    assert leaf.model is sim._model and leaf.kernel.G == 1
    assert 'sleep_edges' not in leaf.inputs and 'sleep_valid' not in leaf.inputs
    assert set(leaf.inputs) & set(program.commits) == sleep_resident.HISTORY | sleep_resident.EVENTS
    assert sleep_resident.HISTORY.isdisjoint(sleep_resident.EVENTS)
    assert set(leaf.outputs) == set(step_sleep.BINDING.writes)
    assert len(set(program.slots.values())) == len(program.commits)
    assert not set(leaf.inputs.values()) & set(leaf.outputs.values())
    frame = _step(sim, bound, sleeping=np.ones((1, 2), bool), wake_request=np.array([[True, False]]))
    equal(frame['active'], [[True, False]])
