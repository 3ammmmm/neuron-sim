"""Resident slider observations checked by indexing a raw trace at ideal deadlines."""

import numpy as np

from neuron_sim.runtime import plan
from neuron_sim.sensors.core.sensor_schedule import host as sensor_schedule
from neuron_sim.sim import Sim
from tests.support import extension_case_runner as gate

XML = '''<mujoco><option timestep="0.5" gravity="0 0 0"/>
<worldbody><body><joint name="slide" type="slide"/><geom size="0.1" mass="1"/></body></worldbody>
<sensor><jointpos joint="slide"/><jointpos joint="slide"/><jointpos joint="slide"/>
<jointvel joint="slide"/></sensor></mujoco>'''
SETTINGS = dict(interval=[.5, .5, 1.5, 1.25], delay=[0, 1, 0, .5])
SEGMENTS = ['sensordata <- sensor_raw', 'sensor_raw <- sensordata', 'sensor_schedule', 'sensordata <- sensor_held']
NENV = 129
FRAMES = 13
RESET = 7
IDS = [2, 128]


def inputs(seed):
    lane = np.random.default_rng(seed).permutation(NENV).astype(np.float32)[:, None]
    return dict(qpos=1 + lane / 8, qvel=1 + lane / 16, qfrc_applied=.5 + lane / 32)


def digits(stamps):
    words = np.zeros((*stamps.shape, 6), np.int32)
    words[..., 0] = stamps
    words[stamps < 0] = -1
    return words


def expected(trace, start):
    """Reconstruct all slots from sample dates, never from a previous queue or held value."""
    now = len(trace) - 1 - start
    rows = np.arange(len(now))
    source = np.full((len(now), 4), -1, np.int32)
    queued = np.full((*source.shape, 3), -1, np.int32)
    queue = np.zeros((*queued.shape, 1), np.float32)
    held = np.zeros(source.shape, np.float32)
    sample, delivery, wait = (np.zeros_like(source) for _ in range(3))
    for channel, (period, stride, lag) in enumerate(((1, 1, 0), (1, 1, 2), (3, 1, 0), (5, 2, 1))):
        count = now * stride // period + 1
        wait[:, channel] = count * period - (now + 1) * stride
        for ordinal in range(len(trace)):
            stamp = (ordinal * period + stride - 1) // stride
            if stamp >= len(trace):
                break
            due = stamp + lag
            sample[now == stamp, channel] = 1
            delivery[now == due, channel] = 1
            source[now >= due, channel] = stamp
            pending = rows[(stamp <= now) & (now < due)]
            queued[pending, channel, stamp % 3] = stamp
            queue[pending, channel, stamp % 3, 0] = trace[start[pending] + stamp, pending, channel]
        valid = rows[source[:, channel] >= 0]
        held[valid, channel] = trace[start[valid] + source[valid, channel], valid, channel]
    return dict(sensor_raw=trace[-1], sensor_clock=digits(now + 1), sensor_wait=wait,
                sensor_queue=queue, sensor_queued_step=digits(queued), sensor_held=held,
                sensor_source_step=digits(source), sensor_valid=(source >= 0).astype(np.int32),
                sensor_sample=sample, sensor_delivery=delivery, sensordata=held)


def raw(entry):
    return np.column_stack([entry['qpos']] * 3 + [entry['qvel']])


def exact(values):
    return {name: dict(kind='exact') for name in values}


def cases(capability, seed):
    gate.require(capability == 'sensor_schedule', 'expected sensor_schedule')
    model = sensor_schedule.configure(Sim(XML)._model, **SETTINGS)
    extension, = plan.declarations(model)
    history = []

    def reference(entry):
        if not entry['time'].any():
            history.clear()
        else:
            history.append(entry['sensor_raw'].copy())
        gate.require(np.all(entry['time'] == len(history) * .5), 'discontinuous time')
        values = expected(np.stack([*history, raw(entry)]), np.zeros(NENV, int))
        return values, exact(values)

    yield dict(name='async_slider', capability=capability, source=XML, nenv=NENV, inputs=inputs(seed),
               segments=SEGMENTS, models={}, extensions=(extension,), frames=[{} for _ in range(FRAMES)],
               outputs=['sensordata', *(spec.name for spec in extension.state)], reference=reference)


def snapshot(sim):
    return sim.read('time', 'qpos', 'qvel', 'qfrc_applied', 'sensordata') | sensor_schedule.read_state(sim)


def hashes(values):
    return {name: gate.digest(value) for name, value in values.items()}


def reset_run(seed):
    """The case runner has no mid-trajectory reset hook. Measure the public reset path separately."""
    sim = Sim(XML, NENV, device='trn')
    sensor_schedule.enable(sim, **SETTINGS)
    initial = inputs(seed)
    sim.write(**initial)
    fresh = snapshot(sim)
    sim.step()
    sensor_schedule.reset(sim)
    sim.write(**initial)
    restored = snapshot(sim)
    gate.compare(restored, fresh, exact(fresh), NENV)
    report = dict(initial=hashes(fresh), restored=hashes(restored), frames=[])
    start = np.zeros(NENV, int)
    trace, observations = [], []
    previous = restored
    for tick in range(FRAMES):
        if tick == RESET:
            start[IDS] = tick
            position = -initial['qpos'][IDS]
            velocity = -initial['qvel'][IDS]
            sensor_schedule.reset(sim, IDS, qpos=position, qvel=velocity)
            target = {name: value.copy() for name, value in previous.items()}
            for name, value in target.items():
                value[IDS] = fresh[name][IDS]
            target['qpos'][IDS] = position
            target['qvel'][IDS] = velocity
            target['qfrc_applied'][IDS] = 0
            after = snapshot(sim)
            report['reset'] = dict(frame=tick, ids=IDS, before=hashes(previous), after=hashes(after),
                                   checks=gate.compare(after, target, exact(target), NENV))
            previous = after
        sample = gate.measure(sim, NENV, SEGMENTS)
        state = snapshot(sim)
        np.testing.assert_array_equal(state['sensor_raw'], raw(previous), strict=True)
        trace.append(state['sensor_raw'])
        want = expected(np.stack(trace), start)
        actual = {name: state[name] for name in want}
        sample['entry_sha256'] = hashes(previous)
        sample['exit_sha256'] = hashes(state)
        sample['checks'] = gate.compare(actual, want, exact(want), NENV)
        report['frames'].append(sample)
        observations.append(actual)
        previous = state
    return report, observations
