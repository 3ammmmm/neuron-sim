"""Public plan dispatch, including compiler-side execution of the sleep advance."""

from contextlib import nullcontext

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim import ops
from neuron_sim.runtime import launcher
from neuron_sim.solver.sleep import step_sleep
from neuron_sim.runtime.flags import bit
from neuron_sim.sim import Sim
from neuron_sim.solver.sleep.sleep_commit.reference import SleepState
from tests.support.chip_probe import resources
from tests.support.cases.sleep_step_reference import sleep_step

XML = '''<mujoco><option timestep="0.125" gravity="0 0 0"/>
<worldbody><body><joint type="slide"/><geom size="0.1" mass="1"/></body></worldbody></mujoco>'''
DT = 1 / 8
PARAMS = dict(linear_threshold=1 / 16, angular_threshold=1 / 8, sleep_duration=7 / 16)


@pytest.fixture(autouse=True)
def recorder():
    yield
    launcher.set_recorder(None)


@pytest.fixture
def compiled(monkeypatch, tmp_path_factory):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from tests.support import compiled as compiled_support

    compile_trn2 = compiled_support.namespace()['compile_trn2']
    simulate = _conv.Kernel.simulate_batch
    launches = []

    def launch(kernel, *args):
        if kernel.segment != step_sleep.BINDING.segment:
            return simulate(kernel, *args)
        folder = tmp_path_factory.mktemp('step_sleep')
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        stats = resources(folder)
        assert neff and stats['neff_bytes'] > 0
        assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
        assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        assert stats['instructions']['DMA'] == kernel.instructions['DMA'] == len(args) + len(outputs)
        launches.append(stats)
        return outputs

    monkeypatch.setattr(_conv.Kernel, 'simulate_batch', launch)
    return launches


def _step(sim, count=1):
    from tests.support import kernel_contract_checks as _testing

    with _testing.simulator_only() if sim._device == 'sim' else nullcontext():
        sim.step(count)
    records = launcher.last_run()['steps']
    advances = [record for record in records if record['segment'] == 'step_sleep']
    assert len(advances) == count
    assert records[-1] is advances[-1]
    for record in advances:
        if sim._device == 'sim':
            assert record['kernel_module'] == ops.label('step_sleep', 'kernel')
            assert record['executed'] == 'simulator' and record['instructions']['Vector'] > 0
        else:
            assert record['kernel'] == ops.label('step_sleep', 'reference')
    return step_sleep.read(sim)


def _compare(actual, frame):
    expected = dict(frame.state._asdict(), quiet_time=frame.quiet_time, body_island=frame.body_island,
                    active=frame.active, wake=frame.wake, first_awake=frame.first_awake,
                    solver_seed=frame.seed, flags=frame.flags)
    for name, value in expected.items():
        if name in ('xpos', 'xquat', 'qvel', 'qacc_warmstart'):
            equal(actual[name][~frame.active].tobytes(), value[~frame.active].tobytes(), err_msg=name)
        if name != 'xquat':
            equal(actual[name], value, strict=True, err_msg=name)
            continue
        assert actual[name].dtype == value.dtype and actual[name].shape == value.shape
        error = abs(actual[name].astype(np.float64) - value)
        ratio = np.max(error / (16 * np.finfo(value.dtype).eps * (1 + abs(value.astype(np.float64)))))
        assert ratio <= 1
    equal(actual['xfrc_applied'], 0)
    equal(actual['wake_request'], False)


def _trajectory(device, nenv, dtype, *, start_asleep=False):
    sim = Sim(XML, nenv, device, dtype)
    shape = (nenv, 5)
    rows = np.arange(nenv)
    labels = np.array([0, 1, 0, 1, 0])
    edges = np.broadcast_to(np.array([[2, 4], [1, 3], [0, 2], [3, 4]], np.int32), (nenv, 4, 2))
    valid = np.ones((nenv, 4), bool)
    valid[:, -1] = False
    inputs = dict(edges=edges, valid=valid, inv_mass=np.full(shape, 0.5, dtype),
                  inv_inertia=np.broadcast_to(np.eye(3, dtype=dtype) / 4, (*shape, 3, 3)))
    origin = np.arange(nenv * 15, dtype=dtype).reshape(*shape, 3) / 16
    quat = np.zeros((*shape, 4), dtype)
    quat[..., 0] = 1
    velocity = np.zeros((*shape, 6), dtype)
    velocity[..., 0] = 1 / 32
    timers = ((rows[:, None] + labels) % 3).astype(dtype) * DT
    timers[:, 2] += DT
    if start_asleep:
        timers.fill(PARAMS['sleep_duration'])
        velocity.fill(0)
    state = SleepState(origin, quat, velocity, np.zeros_like(velocity), np.full(shape, start_asleep))
    step_sleep.enable(sim, nbody=5, nedge=4, **PARAMS, **inputs, quiet_time=timers, **state._asdict())
    pulse = np.zeros_like(velocity)
    target = (2 * rows) % 3
    source = (target != 2)[:, None] & (np.arange(5) == np.where(target == 0, 0, 3)[:, None])
    pulse[source] = [8, -4, 2, 0, 0, 16]
    for index in range(4 if start_asleep else 0, 5 if start_asleep else 6):
        if index == 4:
            step_sleep.write(sim, xfrc_applied=pulse)
        frame = sleep_step(state, timers, xfrc_applied=pulse if index == 4 else np.zeros_like(pulse),
                           dt=DT, **inputs, **PARAMS)
        actual = _step(sim)
        _compare(actual, frame)
        equal(actual['nisland'], 2)
        if index == 3:
            equal(actual['sleeping'], True)
        if index == 4:
            equal(actual['first_awake'], labels == target[:, None])
            equal(actual['xpos'][source] - state.xpos[source], np.broadcast_to([4, -2, 1], (source.sum(), 3)) * DT**2)
        state, timers = frame.state, frame.quiet_time


@pytest.mark.simulator
@pytest.mark.parametrize('device,dtype', [('reference', np.float32), ('reference', np.float64),
                                          pytest.param('sim', np.float32, marks=pytest.mark.simulator)])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_history_and_first_advance(device, dtype, nenv):
    _trajectory(device, nenv, dtype)


@pytest.mark.simulator
@pytest.mark.compiled
def test_compiled_history(compiled):
    _trajectory('sim', 7, np.float32)
    assert len(compiled) == 6


@pytest.mark.simulator
@pytest.mark.compiled
def test_compiled_tail_wake(compiled):
    _trajectory('sim', 129, np.float32, start_asleep=True)
    assert len(compiled) == 2


@pytest.mark.simulator
@pytest.mark.parametrize('device', ['reference', pytest.param('sim', marks=pytest.mark.simulator),
                                    pytest.param('compiled', marks=[pytest.mark.simulator, pytest.mark.compiled])])
def test_moving_support(device, request):
    launches = request.getfixturevalue('compiled') if device == 'compiled' else None
    sim = Sim(XML, 1, 'sim' if launches is not None else device)
    position = np.zeros((1, 1, 2, 3), np.float32)
    position[0, 0, 1, 0] = DT
    acceleration = np.zeros((1, 3, 6), np.float32)
    acceleration[..., 0] = 4
    step_sleep.enable(sim, nbody=3, nedge=1, nsupport=1, nattachment=1, **PARAMS,
                      sleeping=np.ones((1, 3), bool), qacc=acceleration, support_xpos=position,
                      attachments=np.array([[[0, 1]]], np.int32), enabled=np.ones((1, 1), bool),
                      edges=np.array([[[1, 2]]], np.int32), valid=np.ones((1, 1), bool))
    actual = _step(sim)
    equal(actual['first_awake'], [[False, True, True]])
    equal(actual['xpos'][0, :, 0], [0, 4 * DT**2, 4 * DT**2])
    if launches is not None:
        assert len(launches) == 1


@pytest.mark.simulator
@pytest.mark.parametrize('device', ['reference', pytest.param('sim', marks=pytest.mark.simulator)])
def test_forward_and_multi_step(device):
    sim = Sim(XML, 1, device)
    step_sleep.enable(sim, nbody=1, **PARAMS)
    sim.step(0)
    sim.forward()
    assert 'step_sleep' not in [record['segment'] for record in launcher.last_run()['steps']]
    equal(step_sleep.read(sim)['quiet_time'], 0)
    equal(_step(sim, 3)['quiet_time'], 3 * DT)
    equal(_step(sim)['sleeping'], True)
    equal(sim.read('time')['time'], 4 * DT)


@pytest.mark.simulator
@pytest.mark.parametrize('device', ['reference', pytest.param('sim', marks=pytest.mark.simulator)])
def test_request_split_and_merge(device):
    sim = Sim(XML, 1, device)
    edges = np.array([[[0, 1], [1, 2]]], np.int32)
    request = np.array([[True, False, False]])
    accel = np.zeros((1, 3, 6), np.float32)
    accel[..., 0] = 2
    step_sleep.enable(sim, nbody=3, nedge=2, **PARAMS, sleeping=np.ones_like(request), edges=edges,
                      valid=np.ones((1, 2), bool), qacc=accel,
                      qvel=np.full_like(accel, 3), qacc_warmstart=np.full_like(accel, -7))
    equal(_step(sim)['body_island'], [[0, 0, 0]])
    step_sleep.write(sim, valid=np.array([[True, False]]), wake_request=request)
    actual = _step(sim)
    equal(actual['active'], [[True, True, False]])
    equal(actual['qvel'][0, :, 0], [0.25, 0.25, 3])
    equal(actual['qacc_warmstart'][0, :, 0], [2, 2, -7])
    equal(actual['solver_seed'], 0)
    step_sleep.write(sim, valid=np.ones((1, 2), bool), wake_request=request)
    actual = _step(sim)
    equal(actual['first_awake'], [[False, False, True]])
    equal(actual['qvel'][0, :, 0], [0.5, 0.5, 0.25])
    equal(actual['xpos'][0, :, 0], [0.09375, 0.09375, 0.03125])
    equal(actual['wake_request'], False)


@pytest.mark.simulator
@pytest.mark.parametrize('device', ['reference', pytest.param('sim', marks=pytest.mark.simulator)])
def test_held_reset_and_fixed(device):
    sim = Sim(XML, 3, device)
    request = np.ones((3, 1), bool)
    flags = np.array([1 << bit('BAD_STATE'), 0, 0], np.int32)
    step_sleep.enable(sim, nbody=1, **PARAMS, flags=flags, reset=np.array([False, True, False]),
                      fixed=np.array([[False], [False], [True]]), sleeping=request, wake_request=request,
                      qvel=np.full((3, 1, 6), 3, np.float32), qacc_warmstart=np.full((3, 1, 6), -7, np.float32))
    actual = _step(sim)
    equal(actual['active'], False)
    equal(actual['wake_request'][:, 0], [True, False, False])
    equal(actual['qvel'], 3)
    equal(actual['qacc_warmstart'][:, 0, 0], [-7, 0, -7])
    equal(actual['sleeping'][:, 0], [True, False, True])
    step_sleep.write(sim, flags=np.zeros_like(flags))
    equal(_step(sim)['first_awake'][:, 0], [True, False, False])


def test_input_copy_and_validation():
    sim = Sim(XML)
    step_sleep.enable(sim, nbody=1, **PARAMS)
    request = np.ones((1, 1), bool)
    step_sleep.write(sim, wake_request=request)
    request.fill(False)
    step_sleep.read(sim)['wake_request'].fill(False)
    with pytest.raises(ValueError, match='qacc'):
        step_sleep.write(sim, wake_request=request, qacc=np.ones((1, 6), np.float32))
    equal(step_sleep.read(sim)['wake_request'], True)
    with pytest.raises(ValueError, match='active'):
        step_sleep.write(sim, active=request)
