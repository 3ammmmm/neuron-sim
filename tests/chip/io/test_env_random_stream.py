"""Resident stream continuity and explicit Gym episode boundaries."""

import fcntl
import json
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from time import perf_counter

import numpy as np
import pytest

from neuron_sim.envs.gym_batch import GymBatch
from neuron_sim.runtime import launcher, layout, plan, step_extension
from neuron_sim.runtime.accounting import Recorder
from neuron_sim.envs.gym_episode_events import GymEpisodeEvents
from neuron_sim.envs.gym_episode_transition import GymEpisodeTransition
from neuron_sim.io.state.step_batch_views import _Launch
from neuron_sim.sim import Sim
from neuron_sim.io.randomization.env_random_stream.reference import env_random_stream
from tests.support.cases.episode_stream import CHANNEL, FIELDS, LIMIT, Reset, check_episode_trace, episode_script, episode_step_reference, slide_model
from tests.chip.api.test_sim import Boundary
from tests.support.cases import action_reset_joint_reference as drive
from tests.envs.test_async_episode_history import _check_episode_state, _episode_done, _episode_obs
from tests.io.randomization.test_env_random_stream import _scalar
from tests.support.extension_case_runner import compare, digest

pytestmark = pytest.mark.chip

CAPABILITY = 'episode_random_stream'


def _build(model, G=1):
    from neuron_sim.io.randomization.env_random_stream import kernel as stream
    BINDING = replace(stream.BINDING, writes=('words', 'unit', 'counts'))
    return replace(stream.build(model, G, size=2), writes=BINDING.writes)


def _numpy_ref(model, data):
    words, unit, counts = env_random_stream(int(data.seed.view(np.uint32)[0]), data.env_ids.view(np.uint32),
                                            data.episodes.view(np.uint32), int(data.channel.view(np.uint32)[0]),
                                            data.counts.view(np.uint64).ravel(), size=2,
                                            selected=data.selected.astype(bool), dtype=np.float32)
    return data.replace(words=words.view(np.int32), unit=unit, counts=counts.view(np.int32).reshape(-1, 2))


def _extension():
    from neuron_sim.io.randomization.env_random_stream import kernel as stream
    BINDING = replace(stream.BINDING, writes=('words', 'unit', 'counts'))
    shapes = dict(counts=(2,), words=(2,), unit=(2,))
    specs = tuple(layout.FieldSpec(name, shapes.get(name, ()), 'real' if name == 'unit' else 'int', 'step', name)
                  for name in (*BINDING.reads, 'words', 'unit'))
    impl = plan.Implementation(BINDING, _numpy_ref, _build)
    return step_extension.StepExtension(BINDING, 'pre_step', specs, implementation=impl)


def _reference(entry):
    from neuron_sim.io.randomization.env_random_stream import kernel as stream
    BINDING = replace(stream.BINDING, writes=('words', 'unit', 'counts'))
    expected, rules = episode_step_reference(entry)
    counts = entry['counts'].view(np.uint64).ravel()
    keys = [entry[name].view(np.uint32) for name in ('seed', 'env_ids', 'episodes', 'channel')]
    words = np.array([[_scalar(*map(int, key), int(address) + offset) for offset in range(2)]
                      for *key, address in zip(*keys, counts, strict=True)], np.uint32)
    after = counts + entry['selected'].astype(np.uint64) * 2
    expected.update(words=words.view(np.int32), unit=(words >> 8).astype(np.float32) * 2**-24,
                    counts=after.view(np.int32).reshape(-1, 2))
    return expected, rules | {name: dict(kind='exact') for name in BINDING.writes}


def cases(capability, seed):
    from neuron_sim.io.randomization.env_random_stream import kernel as stream
    BINDING = replace(stream.BINDING, writes=('words', 'unit', 'counts'))
    if capability != CAPABILITY:
        raise ValueError(capability)
    size = 129
    script = episode_script(size, seed, order=np.random.default_rng(seed).permutation(size))
    initial = dict(seed=np.full(size, seed, np.uint32).view(np.int32), env_ids=script.env_ids.view(np.int32),
                   channel=np.full(size, CHANNEL, np.int32), counts=script.starts.view(np.int32).reshape(size, 2))
    frames = []
    episodes = np.zeros(size, np.int32)
    selected = np.ones(size, np.int32)
    for event in script.events:
        if isinstance(event, Reset):
            if event.ids is not None:
                selected[event.ids] = 1
                episodes[event.ids] += 1
        else:
            frames.append(dict(ctrl=event, selected=selected.copy(), episodes=episodes.copy()))
            selected.fill(0)
    zeros = np.zeros((size, 2), np.float32)
    yield dict(name='interleaved', capability=capability, source=slide_model(), nenv=size,
               inputs=dict(qpos=zeros, qvel=zeros.copy()), extensions=(_extension(),), initial=initial,
               frames=frames, segments=[BINDING.segment, 'check_state'], models={},
               outputs=(*FIELDS, *BINDING.writes), reference=_reference)


def _batch(source, size, **options):
    batch = GymBatch(source, size, **options)
    batch.sim = Sim(source, size, 'trn')
    batch.sim.step()
    batch.reset()
    return batch


def _draw(launch, kernel, script, generation, counts, selected):
    from neuron_sim.io.randomization.env_random_stream import kernel as stream
    data = stream.bind(script.seed, script.env_ids, generation, CHANNEL, counts, size=script.width, selected=selected)
    outputs = []
    for args in kernel.batches(data):
        words, _, after = launch(kernel, *args)
        outputs.append((launch.download(words), launch.download(after)))
    words, after = (np.concatenate(parts)[:data.nenv] for parts in zip(*outputs, strict=True))
    return words.view(np.uint32), after.view(np.uint64).ravel()


def _executes(boundary, mark):
    """The device executions observed since ``boundary.pending[mark]``."""
    return sum(item[0] == 'execute' for item in boundary.pending[mark:])


def _record(boundary, start, step, draws, *, report=None, forward=0):
    """Check and summarise the calls of one event.

    ``report`` is the step's launcher record (by default ``launcher.last_run()``); ``forward`` counts the
    device executions of the forward GymBatch runs on the rows it resets.
    """
    elapsed = perf_counter() - start
    calls = Counter(item[0] for item in boundary.pending)
    transfers = {kind: sum(item[-1] for item in boundary.pending if item[0] == kind) for kind in ('in', 'out')}
    boundary.pending.clear()
    physics = []
    if step:
        report = launcher.last_run() if report is None else report
        assert report['execution'] == 'chip' and report['device'] == 'trn' and report['nstep'] == 1
        for stage in report['steps']:
            assert stage['execution'] == 'chip' and not stage['uploads']
            physics.extend(stage['launches'])
        assert all(item['executed'] == 'chip' and item['seconds'] > 0 for item in physics)
        assert {'actuation', 'integrate_euler'} <= {item['kernel'] for item in physics}
    assert calls['execute'] == len(physics) + draws['calls'] + forward
    assert min(transfers.values()) > 0
    return dict(wall_seconds=elapsed, calls=dict(calls), transfer_bytes=transfers, random=draws,
                forward_launches=forward,
                physics_launches=len(physics), physics_seconds=sum(item['seconds'] for item in physics),
                physics_peak=max((item['sbuf_peak'] for item in physics), default=None))


def _episodes(script, boundary):
    from neuron_sim.io.randomization.env_random_stream import kernel as stream
    size = len(script.env_ids)
    batch = _batch(slide_model(), size, fields=FIELDS, max_episode_steps=LIMIT,
                   observation=lambda state: np.column_stack([state[name] for name in FIELDS]),
                   terminated=lambda state: state['qvel'][:, 0] > .75)
    events = GymEpisodeEvents(size)
    recorder = Recorder()
    launch = _Launch(batch.sim._model, recorder)
    kernel = replace(stream.build(size=script.width), input_names=stream.BINDING.reads,
                     output_names=stream.BINDING.writes)
    counts = script.starts.copy()
    empty = np.zeros(size, bool)
    _draw(launch, kernel, script, events.generation, counts, empty)
    words = np.empty((size, script.width), np.uint32)
    pending = empty.copy()
    final_episode = np.full(size, -1, np.int64)
    final_obs = np.zeros((size, 7), np.float32)
    trace, records = [], []
    boundary.pending.clear()
    for event in script.events:
        recorder.reset()
        start = perf_counter()
        generation = events.generation
        reset = isinstance(event, Reset)
        forward = 0
        if reset:
            mark = len(boundary.pending)
            obs, info = batch.reset(event.ids, **event.overrides)
            # GymBatch runs the reset rows forward on the device; no other kernel runs in a reset.
            forward = _executes(boundary, mark)
            assert (forward > 0) == (event.ids is None or len(event.ids) > 0)
            selected = np.ones(size, bool)
            if event.ids is not None:
                selected = events.commit_reset(generation, event.ids)
                np.testing.assert_array_equal(selected, np.isin(np.arange(size), event.ids))
                assert not events.commit_reset(generation, event.ids).any()
            pending[selected] = False
            drawn, counts = _draw(launch, kernel, script, events.generation, counts, selected)
            words[selected] = drawn[selected]
            terminated = truncated = empty
        else:
            entry = batch.sim.read('qpos', 'qvel', 'time')
            transition = GymEpisodeTransition(batch.step(event.copy())).finish()
            obs, _, terminated, truncated, info = transition.step
            result = events.step(generation, info['elapsed_steps'], terminated, truncated)
            assert result.accepted.all()
            for end in result.ends:
                slot = np.flatnonzero(transition.final_env_ids == end.env_id).item()
                final_obs[end.env_id] = transition.final_observation[slot]
                final_episode[end.env_id] = end.generation
            pending = np.isin(np.arange(size), result.reset_ids)
            compare(batch.sim.read(*FIELDS), *episode_step_reference(entry | dict(ctrl=event)), size)
        preview, after = _draw(launch, kernel, script, events.generation + 1, counts, empty)
        np.testing.assert_array_equal(after, counts, strict=True)
        elapsed = info['elapsed_steps']
        trace.append(dict(env_ids=script.env_ids.copy(), episodes=events.generation.astype(np.uint32),
                          elapsed=elapsed, terminated=terminated, truncated=truncated, pending=pending.copy(),
                          obs=obs, final_obs=final_obs.copy(), final_episode=final_episode.copy(),
                          ctrl=batch.sim.read('ctrl')['ctrl'], action_valid=(elapsed > 0) & ~pending,
                          counts=counts.copy(), words=words.copy(), next_words=preview))
        record = _record(boundary, start, not reset, recorder.report()['totals'], forward=forward)
        assert record['random']['calls'] == (1 + reset) * ((size + 127) // 128)
        records.append(dict(record, event='reset' if reset else 'step',
                            hashes={name: digest(array) for name, array in trace[-1].items()}))
    check_episode_trace(script, trace)
    return trace, records


def _filtered(boundary):
    size = 7
    batch = _batch(drive.XML, size, fields=drive.FIELDS, observation=_episode_obs, terminated=_episode_done)
    rows = np.arange(size)
    records = []
    events = GymEpisodeEvents(size)
    boundary.pending.clear()
    # GymBatch runs the rows it resets forward, so the reference does too; the other rows stay bitwise as they were.
    for frame in drive.action_reset_joint_reference(size, [[6, 0], [0, 2], [], [4, 6]], np.float32, forward=True):
        start = perf_counter()
        obs, _, done, truncated, info = batch.step(frame.action.copy())
        stepped = launcher.last_run()
        terminal = batch.sim.read(*drive.FIELDS)
        _check_episode_state(terminal, frame.terminal, rows)
        np.testing.assert_array_equal(obs, _episode_obs(terminal))
        np.testing.assert_array_equal(done, np.isin(rows, frame.reset['env_ids']))
        np.testing.assert_array_equal(info['elapsed_steps'], frame.elapsed)
        result = events.step(events.generation, info['elapsed_steps'], done, truncated)
        mark = len(boundary.pending)
        reset_obs, reset_info = batch.reset(**frame.reset)
        forward = _executes(boundary, mark)
        assert (forward > 0) == bool(done.any())
        np.testing.assert_array_equal(events.commit_reset(result.generation, result.reset_ids), done)
        np.testing.assert_array_equal(events.generation, frame.generation)
        np.testing.assert_array_equal(reset_info['elapsed_steps'], np.where(done, 0, frame.elapsed))
        after = batch.sim.read(*drive.FIELDS)
        _check_episode_state(after, frame.after, rows)
        np.testing.assert_array_equal(reset_obs, _episode_obs(after))
        for name in drive.FIELDS:
            assert after[name][~done].tobytes() == terminal[name][~done].tobytes()
        records.append(dict(_record(boundary, start, True, Recorder().report()['totals'], report=stepped,
                                    forward=forward),
                            terminal=digest(obs), after=digest(reset_obs), activation=digest(after['act'])))
    return records


def _script():
    return episode_script(129, 2969, order=np.random.default_rng(1361).permutation(129))


def _run(level):
    script = _script()
    with pytest.MonkeyPatch.context() as patch:
        boundary = Boundary(patch)
        trace, records = _episodes(script, boundary)
        filtered = _filtered(boundary)
    launcher.set_recorder(None)
    report = dict(level=level, seed=script.seed, nenv=len(script.env_ids), events=records, filtered=filtered)
    return script, trace, report


@pytest.fixture(scope='module', params=['3', '4'])
def replay(request, tmp_path_factory):
    if not hasattr(request.config, 'workerinput'):
        return _run(request.param)
    folder = tmp_path_factory.getbasetemp().parent
    with (folder / 'episode_stream.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not (folder / 'episode_stream-4.npz').exists():
            for level in ('3', '4'):
                _, trace, report = _run(level)
                np.savez(folder / f'episode_stream-{level}.npz', report=json.dumps(report),
                         **{key: np.stack([frame[key] for frame in trace]) for key in trace[0]})
        with np.load(folder / f'episode_stream-{request.param}.npz') as archive:
            columns = {key: archive[key] for key in archive.files if key != 'report'}
            script = _script()
            trace = [{key: values[index] for key, values in columns.items()} for index in range(len(script.events))]
            return script, trace, json.loads(str(archive['report']))


@pytest.mark.parametrize('field', ['counts', 'ctrl', 'final_obs', 'words', 'episodes'])
def test_reject_bad_boundary(replay, field):
    script, actual, _ = replay
    trace = deepcopy(actual)
    index = next(index for index, event in enumerate(script.events) if isinstance(event, Reset)
                 and event.ids is not None and event.ids.size)
    row = script.events[index].ids[0]
    if field == 'counts':
        trace[index][field][row] += script.width
    elif field == 'final_obs':
        trace[index][field][row] = trace[index]['obs'][row]
    else:
        trace[index][field][row] = trace[index - 1][field][row]
    with pytest.raises(AssertionError, match=f'event {index}: {field}'):
        check_episode_trace(script, trace)
