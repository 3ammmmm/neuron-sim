"""Independent absolute deadlines, not a second ring-buffer implementation.

Then plan boundaries, configuration ownership and the reset protocol, and the observation leaf run in a real
plan, including compiled BIR replay.
"""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.runtime import launcher, plan
from neuron_sim.sensors.core.sensor_schedule import host as sensor_schedule
from neuron_sim.sensors.core.sensor_schedule import reference as numpy_ref
from neuron_sim.sim import Sim
from tests.runtime.test_touch_plan import XML
from tests.sensors.observation.test_observation_schedule import compiled as compiled

SCENE = XML.replace('<touch ', '<touch cutoff="2" ').replace(
    '<site name="pad"', '<site name="pad" pos=".03125 -.015625 0" quat="0 1 0 0"').replace(
    '<joint type=', '<joint name="slide" type=').replace('</sensor>', '''<rangefinder site="pad"/>
    <framepos objtype="site" objname="pad"/><jointvel joint="slide"/></sensor>''')
SETTINGS = dict(interval=[.004, .005, .002, .006], delay=[.004, .001, .004, 0])
SLICES = (slice(0, 1), slice(1, 2), slice(2, 5), slice(5, 6))
DELAYS = (2, 1, 2, 0)


def timeline(device, nenv, dtype=np.float32, frames=12):
    sim = Sim(SCENE, nenv, device=device, dtype=dtype)
    sensor_schedule.enable(sim, **SETTINGS)
    histories = [[] for _ in range(nenv)]
    for tick in range(frames):
        if tick == 6:
            sensor_schedule.reset(sim, [nenv - 1])
            histories[-1].clear()
        env = np.arange(nenv)
        height = np.where((tick + env) % 4 == 0, 0, (128 + tick + env) / 256).astype(dtype)
        speed = np.where(height == 0, 0, tick - env).astype(dtype)
        sim.write(qpos=height[:, None], qvel=speed[:, None])
        sim._data.sensordata.fill(-777)
        sim.step()
        records = [step for step in launcher.last_run()['steps'] if step['segment'] == 'sensor_schedule']
        assert len(records) == 1 and records[0]['execution'] == ('reference' if device == 'reference' else 'simulator')
        state = sensor_schedule.read_state(sim)
        raw = np.column_stack((2 * (height == 0), height + .0625, np.full(nenv, .03125),
                               np.full(nenv, -.015625), height + .0625, speed)).astype(dtype)
        assert_array_equal(state['sensor_raw'], raw)
        expected = np.zeros_like(raw)
        queue = np.zeros_like(state['sensor_queue'])
        queued = np.full((nenv, 4, 3), -1)
        source = np.full((nenv, 4), -1)
        samples = np.zeros_like(source)
        deliveries = np.zeros_like(source)
        for row, history in enumerate(histories):
            history.append(raw[row])
            now = len(history) - 1
            for channel, block in enumerate(SLICES):
                deadlines = (range(0, frames, 2), (0, 3, 5, 8, 10), range(frames), range(0, frames, 3))[channel]
                samples[row, channel] = now in deadlines
                for stamp in deadlines:
                    if stamp > now:
                        break
                    due = stamp + DELAYS[channel]
                    if due <= now:
                        expected[row, block] = history[stamp][block]
                        source[row, channel] = stamp
                        deliveries[row, channel] = due == now
                    else:
                        queued[row, channel, stamp % 3] = stamp
                        queue[row, channel, stamp % 3, :block.stop - block.start] = history[stamp][block]
        assert_array_equal(state['sensor_clock'][:, 0], list(map(len, histories)))
        assert_array_equal(state['sensor_sample'], samples)
        assert_array_equal(state['sensor_delivery'], deliveries)
        assert_array_equal(state['sensor_queue'], queue)
        assert_array_equal(state['sensor_queued_step'][..., 0], queued)
        assert_array_equal(state['sensor_source_step'][..., 0], source)
        assert_array_equal(state['sensor_valid'], source >= 0)
        assert_array_equal(state['sensor_held'], expected)
        assert_array_equal(sim.read('sensordata')['sensordata'], expected)


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_timeline(nenv, dtype):
    timeline('reference', nenv, dtype)


def test_commit_boundary():
    sim = Sim(SCENE)
    base = sim._model
    sensor_schedule.enable(sim, **SETTINGS)
    schedule = plan.build_plan(sim._model)
    names = [step.name for step in schedule.steps]
    assert names.count('sensor_schedule') == names.count('sensordata <- sensor_held') == 1
    for producer in ('sensor_touch', 'range_scan', 'sensor_pos_frame', 'sensor_vel_scalar'):
        assert names.index('sensordata <- sensor_raw') < names.index(producer) < names.index('sensor_raw <- sensordata')
    assert names.index('sensor_raw <- sensordata') < names.index('integrate_euler') < names.index('sensor_schedule')
    assert names.index('sensor_schedule') < names.index('sensordata <- sensor_held')
    for steps in (plan.forward_steps(schedule), plan.build_plan(base).steps,
                  plan.build_plan(sim._model, through='acceleration').steps):
        assert not {'sensor_schedule', 'sensor_raw <- sensordata', 'sensordata <- sensor_held'} & {
            step.name for step in steps}


def test_fusion_preserves_commit_boundary():
    sim = Sim(SCENE)
    with plan.fused():
        assert plan.build_plan(sim._model).fusion_candidate
        sensor_schedule.enable(sim, **SETTINGS)
        schedule = plan.build_plan(sim._model)
        assert not schedule.fusion_candidate and not plan.fusion_groups(schedule)
        sim.step(2)
        state = sensor_schedule.read_state(sim)
        assert_array_equal(state['sensor_clock'][:, 0], 2)
        assert_array_equal(sim.read('sensordata')['sensordata'], [[0, .0625, 0, 0, 0, 0]])


def test_forward_does_not_advance():
    sim = Sim(SCENE, 2)
    sensor_schedule.enable(sim, **SETTINGS)
    sim.step(3)
    before = sensor_schedule.read_state(sim)
    assert_array_equal(before['sensor_clock'][:, 0], 3)
    sim.forward()
    sim.step(0)
    for name, value in sensor_schedule.read_state(sim).items():
        assert_array_equal(value, before[name])
    sim.step()
    assert_array_equal(sensor_schedule.read_state(sim)['sensor_clock'][:, 0], 4)


def test_next_producer_reads_raw_not_publication(monkeypatch):
    sim = Sim(SCENE, 2)
    sensor_schedule.enable(sim, delay=.004)
    sim.step()
    raw = sensor_schedule.read_state(sim)['sensor_raw']
    assert np.any(raw) and not sim.read('sensordata')['sensordata'].any()
    original = launcher.run_segment
    inputs = []

    def observe(model, data, segment, **kwargs):
        if segment == 'sensor_pos_frame':
            inputs.append(data.sensordata.copy())
        return original(model, data, segment, **kwargs)

    monkeypatch.setattr(launcher, 'run_segment', observe)
    sim.step()
    assert_array_equal(inputs, [raw])


def test_model_and_batch_ownership():
    base = Sim(SCENE, 2)
    first = sensor_schedule.configure(base._model, delay=.004)
    second = sensor_schedule.configure(base._model, delay=0)
    delayed = launcher.run_plan(first, base._data, device='reference', nstep=2)
    immediate = launcher.run_plan(second, base._data, device='reference', nstep=1)
    assert_array_equal(delayed.sensordata, 0)
    assert immediate.sensordata[0, 0] > 0
    assert_array_equal(immediate.sensordata, immediate.sensor_raw)
    with pytest.raises(ValueError, match='another model'):
        launcher.run_plan(first, immediate, device='reference', nstep=1)
    fresh = launcher.run_plan(first, base._data, device='reference', nstep=1)
    assert_array_equal(fresh.sensor_clock[:, 0], 1)
    assert_array_equal(delayed.sensor_clock[:, 0], 2)
    base.step()
    assert_array_equal(base.read('sensordata')['sensordata'], immediate.sensordata)


def test_native_timing():
    xml = SCENE.replace('<rangefinder ', '<rangefinder nsample="4" interval=".005" delay=".004" ')
    sim = Sim(xml)
    original = sim._model
    sensor_schedule.enable(sim)
    assert original.nhistory == 10 and sim._model.nhistory == 0
    for tick, expected in enumerate((0, 0, .0625, .0625, .0625, 3.0625)):
        sim.write(qpos=np.array([[tick]], np.float32))
        sim.step()
        assert sim.read('sensordata')['sensordata'][0, 1] == expected


def test_partial_reset_all_fields():
    sim = Sim(SCENE, 3)
    sensor_schedule.enable(sim, **SETTINGS)
    fresh = sensor_schedule.read_state(sim)
    sim.step(5)
    prior = sensor_schedule.read_state(sim)
    sensor_schedule.reset(sim, [2, 0])
    for name, value in sensor_schedule.read_state(sim).items():
        assert_array_equal(value[[2, 0]], fresh[name][[2, 0]])
        assert_array_equal(value[1], prior[name][1])
    sim.step()
    assert_array_equal(sensor_schedule.read_state(sim)['sensor_clock'][:, 0], [1, 6, 1])


@pytest.mark.parametrize('invalid', [dict(interval=-1), dict(delay=np.nan), dict(delay=[1, 2]),
                                     dict(interval=np.inf), dict(delay=5), dict(interval=True)])
def test_reject_before_binding(invalid):
    sim = Sim(SCENE)
    original = sim._model
    with pytest.raises(ValueError):
        sensor_schedule.enable(sim, **invalid)
    assert sim._model is original and not plan.declarations(original)


@pytest.fixture(scope='module')
def program():
    from neuron_sim.sensors.core.sensor_schedule import kernel

    sim = Sim(SCENE)
    sensor_schedule.enable(sim, **SETTINGS)
    return kernel.build(sim._model)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_nki_plan(nenv):
    from tests.support import kernel_contract_checks as _testing

    with _testing.simulator_only():
        timeline('sim', nenv, frames=12 if nenv == 7 else 3)


@pytest.mark.simulator
@pytest.mark.compiled
def test_trn2_plan(compiled, monkeypatch):
    from neuron_sim.runtime.conv import Kernel

    simulate = Kernel.simulate_batch
    calls = []

    def replay(self, *inputs):
        if self.segment != 'sensor_schedule':
            return simulate(self, *inputs)
        calls.append(inputs[0].shape)
        return compiled(*inputs)

    monkeypatch.setattr(Kernel, 'simulate_batch', replay)
    timeline('sim', 7)
    assert len(calls) == 12


@pytest.mark.parametrize('backend', [pytest.param('nki', marks=pytest.mark.compiled),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_history(backend, nenv, compiled, program, monkeypatch):
    sim = Sim(SCENE, nenv)
    sensor_schedule.enable(sim, **SETTINGS)
    data = sim._data
    if backend == 'trn2':
        monkeypatch.setattr(program, 'simulate_batch', compiled)
    data.sensor_clock[:, 0] = 2047 - np.arange(nenv) % 3
    data.sensor_clock[:, 2] = np.arange(nenv) % 128
    rng = np.random.default_rng(633)
    for _ in range(5):
        data = data.replace(sensor_raw=rng.normal(size=data.sensor_raw.shape).astype(np.float32))
        reference = numpy_ref.run(sim._model, data)
        actual = program.simulate(data)
        for field in program.writes:
            assert_array_equal(getattr(actual, field), getattr(reference, field), strict=True, err_msg=field)
        data = actual
