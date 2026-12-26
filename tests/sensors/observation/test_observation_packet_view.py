"""Compare independent histories on NKI and the scheduled trn2 program."""

import subprocess
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.sensors.observation.observation_packet_view.reference import observation_packet_view
from neuron_sim.sensors.observation.observation_packet_view.reference import observation_packet_view as reference
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


def _compile(program, folder, batch):
    from nki import _config
    from neuron_sim.runtime import conv as _conv
    compile_trn2 = compiled_support.namespace()['compile_trn2']
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, first = compile_trn2(program.function, *batch, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    log = (folder / 'log-neuron-cc.txt').read_text()
    assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
    stats = resources(folder)
    assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    assert stats['instructions']['DMA'] == len(program.reads) + len(program.writes)
    work = folder / 'sg00'
    graph, = work.glob('bir_debug.*after-hbm_usage*.json')
    driver = Path(find_spec('neuronxcc').origin).parent / 'starfish/bin/walrus_driver'
    paths = [work / f'value_output_{index}-birsim.npy' for index in range(len(program.writes))]

    def replay(inputs):
        for name, array in zip(program.reads, inputs, strict=True):
            np.save(work / f'{name}.npy', array)
        for path in paths:
            path.unlink()
        subprocess.run([driver, '-i', graph, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}',
                        f'--act-root-json={(work / "act_info.json").resolve()}'], cwd=work, check=True, timeout=45)
        return tuple(np.load(path) for path in paths)

    for actual, expected in zip(replay(batch), first, strict=True):
        assert_array_equal(actual, expected, strict=True)
    return replay


@pytest.fixture(scope='module', params=['nki', 'trn2'])
def run(request, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.sensors.observation.observation_packet_view import kernel
    model = kernel.Layout(2, 6, 3)
    program = kernel.build(model)
    assert 0 < program.sbuf_peak <= _conv.CAPACITY
    replay = None

    def launch(*args, **kwargs):
        nonlocal replay
        data = kernel.bind(*args, **kwargs)
        batches = (data.nenv + 127) // 128
        if request.param == 'nki':
            witness = patch.object(program, 'simulate_batch', wraps=program.simulate_batch)
            with _testing.simulator_only(), witness as spy:
                updated, info = _conv.run_segment(model, data, kernel.BINDING.segment)
            assert info['executed'] == 'simulator' and info['kernel_module'] == ops.label('observation_packet_view',
                                                                                           'kernel')
            assert spy.call_count == batches
            assert info['instructions']['DMA'] == batches * program.instructions['DMA']
        else:
            if replay is None:
                replay = _compile(program, tmp_path_factory.mktemp('packets'), next(program.batches(data)))
            outputs = [replay(batch) for batch in program.batches(data)]
            assert len(outputs) == batches
            changes = {}
            for name, pieces in zip(program.writes, zip(*outputs, strict=True), strict=True):
                host = getattr(data, name)
                raw = np.concatenate(pieces)[:data.nenv].reshape(host.shape)
                assert raw.dtype == (np.float32 if name == 'observation' else np.int32)
                if host.dtype == bool:
                    assert np.isin(raw, (0, 1)).all()
                changes[name] = raw.astype(host.dtype)
            updated = data.replace(**changes)
        return kernel.result(updated, model.packets)

    return launch


def _stream(run, table, frames, timeout=(2, 5)):
    expected = actual = None
    for clock, ids in frames:
        previous = actual
        if previous is not None:
            for array in previous:
                array.flags.writeable = False
        expected = reference(*table, clock, timeout, expected, reset_ids=ids)
        actual = run(*table, clock, timeout, previous, reset_ids=ids)
        assert actual._fields == expected._fields
        for name, value, target in zip(actual._fields, actual, expected, strict=True):
            assert_array_equal(value, target, strict=True, err_msg=f'{name} at {clock}')
            if previous is not None:
                assert not np.shares_memory(value, getattr(previous, name))
    return actual


def _kernel_table(nenv):
    values = np.arange(nenv * 36, dtype=np.float32).reshape(nenv, 2, 6, 3) + 1
    return [values, np.ones(values.shape, bool), 0, [8, 2, 8, 11, 10, 11], 0, [2, 3, 4, 8, 7, 6]]


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_four_frames(run, nenv):
    table = _kernel_table(nenv)
    table[2] = np.zeros((nenv, 2, 6), np.int64)
    table[2][::2, 0, 4:] = 1
    table[4] = [1, 0, 2, 7, 5, 4]
    ids = list(range(0, nenv, 4))
    actual = _stream(run, table, [(2, []), (3, []), (5, ids), (8, [])])
    assert_array_equal(actual.observation[ids, 0], table[0][ids, 0, 5])
    assert not actual.pending.any()
    assert (actual.sequence[ids, 1] == -1).all()


@pytest.mark.simulator
@pytest.mark.compiled
def test_arrival_and_slot_ties(run):
    table = _kernel_table(7)
    table[3] = [9, 9, 9, 7, 8, 9]
    table[5] = [[3, 2, 2, 1, 4, 5], [3, 2, 1, 1, 4, 5]]
    actual = _stream(run, table, [(5, [])])
    assert_array_equal(actual.observation[:, 0], table[0][:, 0, 1])
    assert_array_equal(actual.observation[:, 1], table[0][:, 1, 2])
    assert (actual.duplicate == 3).all() and (actual.stale == 2).all()


@pytest.mark.simulator
@pytest.mark.compiled
def test_missing_and_nonfinite(run):
    table = _kernel_table(7)
    table[0][:, :, :3, 1] = [np.inf, np.nan, -np.inf]
    table[1][:, 0, 3:, 2] = False
    table[2] = [1, 0, 0, 0, 0, 0]
    actual = _stream(run, table, [(9, [])])
    assert (actual.incomplete[:, 0] == 5).all() and (actual.wrong_generation == 1).all()


@pytest.mark.simulator
@pytest.mark.compiled
def test_exact_ticks(run):
    table = _kernel_table(1)
    high = 2**63 - 1
    table[3] = [high - 1, high, high, 1 << 42, 1 << 21, 0]
    table[4] = [0, 3, 2, 1, 1, 1]
    table[5] = [high - 3, high, high - 1, 2, 3, 4]
    _stream(run, table, [(1 << 42, []), (high - 2, []), (high, [])], (high - 2, high))


@pytest.mark.simulator
@pytest.mark.compiled
def test_branch_reset_carry(run):
    table = _kernel_table(7)
    boundary = 1 << 42
    table[2] = [boundary - 1, boundary, boundary + 1, boundary, boundary - 1, 0]
    initial = _stream(run, table, [(0, [])])._replace(generation=np.full(7, boundary - 1, np.int64))
    snapshot = tuple(array.copy() for array in initial)
    for ids in ([0, 3, 6], [], [1, 2, 4, 5]):
        actual = run(*table, 8, 3, initial, reset_ids=ids)
        expected = reference(*table, 8, 3, initial, reset_ids=ids)
        for value, target in zip(actual, expected, strict=True):
            assert_array_equal(value, target, strict=True)
        for value, target in zip(initial, snapshot, strict=True):
            assert_array_equal(value, target, strict=True)


@pytest.mark.simulator
@pytest.mark.compiled
def test_permuted_streams(run):
    rng = np.random.default_rng(184)
    shape = (129, 2, 6)
    for _ in range(2):
        values = rng.normal(size=(*shape, 3)).astype(np.float32)
        sample = rng.integers(0, 5, shape)
        table = (values, rng.random(values.shape) > .08, rng.integers(0, 2, shape), rng.integers(0, 4, shape),
                 sample, sample + rng.integers(0, 6, shape))
        offset = np.arange(129) % 3
        _stream(run, table, [(offset + 2, []), (offset + 5, [1, 1, 127, 128]), (offset + 10, [])])


@pytest.mark.simulator
def test_nki_empty_table():
    from neuron_sim.sensors.observation.observation_packet_view import kernel
    values = np.empty((7, 1, 0, 2), np.float32)
    table = (values, np.empty(values.shape, bool), 0, 0, 0, 0)
    _stream(kernel.observation_packet_view, table, [(0, []), (1, [2])], 0)


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_table(dtype, sequence, arrival, sample_time=0, generation=0):
    values = np.arange(1, 2 * len(sequence) + 1, dtype=dtype).reshape(1, 1, -1, 2)
    return values, np.ones_like(values, bool), generation, sequence, sample_time, arrival


def test_late_old_packet_cannot_overwrite(dtype):
    table = _reference_table(dtype, [9, 3, 3, 9], [2, 4, 5, 5], [1, 0, 0, 1])
    first = observation_packet_view(*table, 2, 3)
    assert first.pending_count.item() == 3
    second = observation_packet_view(*table, 5, 3, first)
    np.testing.assert_array_equal(second.observation, [[[1, 2]]])
    assert second.sequence.item() == 9
    assert second.age.item() == 4 and second.timed_out.item()
    assert (second.accepted.item(), second.stale.item(), second.duplicate.item()) == (0, 1, 2)
    assert first.pending_count.item() == 3 and first.pending.sum() == 3


@pytest.mark.parametrize('arrival,slot', [([3, 1, 2, 1], 1), ([1, 1, 1, 1], 0)])
def test_ties_and_duplicate_payloads(dtype, arrival, slot):
    table = _reference_table(dtype, [7, 7, 2, 7], arrival)
    result = observation_packet_view(*table, 3, 4)
    np.testing.assert_array_equal(result.observation, table[0][:, :, slot])
    assert (result.accepted.item(), result.duplicate.item(), result.stale.item()) == (1, 2, 1)


def test_missing_channels_do_not_mix_or_reserve_sequence(dtype):
    table = _reference_table(dtype, [4, 4, 3, 4, 5], [1, 1, 1, 2, 2])
    table[1][0, 0, 0, 0] = table[1][0, 0, 1, 1] = False
    table[0][0, 0, 4, 1] = np.nan
    first = observation_packet_view(*table, 1, 3)
    np.testing.assert_array_equal(first.observation, [[[5, 6]]])
    assert first.incomplete.item() == 2
    second = observation_packet_view(*table, 2, 3, first)
    np.testing.assert_array_equal(second.observation, [[[7, 8]]])
    assert second.incomplete.item() == 1 and not second.duplicate.item()


def test_reset_reuses_sequence_after_early_and_late_packets(dtype):
    table = _reference_table(dtype, [8, 0, 9, 0], [0, 1, 3, 3], generation=[0, 1, 0, 1])
    first = observation_packet_view(*table, 1, 5)
    assert first.wrong_generation.item() == 1
    empty = observation_packet_view(*table, 2, 5, first, reset_ids=[0])
    assert empty.sequence.item() == -1 and empty.timed_out.item()
    assert not empty.observation.any() and not empty.age.any()
    result = observation_packet_view(*table, 3, 5, empty)
    assert result.wrong_generation.item() == 1 and result.sequence.item() == 0
    np.testing.assert_array_equal(result.observation, [[[7, 8]]])


def test_age_and_timeout_without_redelivery(dtype):
    table = _reference_table(dtype, [0], [5], [3])
    state = None
    for now, age, timed_out, accepted in [(4, 0, True, 0), (5, 2, False, 1), (5, 2, False, 0), (6, 3, True, 0)]:
        state = observation_packet_view(*table, now, 3, state)
        assert (state.age.item(), state.timed_out.item(), state.accepted.item()) == (age, timed_out, accepted)
        assert not state.duplicate.any()
    np.testing.assert_array_equal(state.observation, [[[1, 2]]])


def test_empty_table(dtype):
    result = observation_packet_view(*_reference_table(dtype, np.array([], int), 0), 0, 0)
    assert result.pending.shape == (1, 1, 0)
    assert result.timed_out.all() and result.sequence.item() == -1
    assert not result.observation.any() and not result.pending_count.any()


def _events(table, times, resets, timeout):
    values, present, generation, sequence, sample, arrival = table
    for env, group in np.ndindex(values.shape[:2]):
        key = env, group
        queue = sorted(range(values.shape[2]), key=lambda slot: arrival[key][slot])
        episode = 0
        history = set()
        held = None
        seen = np.zeros(len(queue), bool)
        for frame, clock in enumerate(times):
            now = clock[env]
            if env in resets[frame]:
                episode += 1
                held = None
                history.clear()
                seen.fill(False)
            wrong = incomplete = duplicate = stale = accepted = 0
            while queue and arrival[key][queue[0]] <= now:
                slot = queue.pop(0)
                index = env, group, slot
                number = sequence[index]
                if generation[index] != episode:
                    wrong += 1
                    continue
                if not all(present[index]) or not all(np.isfinite(values[index])):
                    incomplete += 1
                    continue
                seen[slot] = True
                if number in history:
                    duplicate += 1
                    continue
                history.add(number)
                if held is not None and number < sequence[held]:
                    stale += 1
                else:
                    stale += accepted
                    held = index
                    accepted = 1
            pending = np.zeros(values.shape[2], bool)
            pending[queue] = True
            age = 0 if held is None else now - sample[held]
            yield frame, key, episode, dict(
                observation=np.zeros(values.shape[-1], values.dtype) if held is None else values[held],
                sequence=-1 if held is None else sequence[held], sample_time=-1 if held is None else sample[held],
                pending=pending, seen=seen.copy(), age=age, timed_out=held is None or age >= timeout[group],
                accepted=accepted, duplicate=duplicate, wrong_generation=wrong, incomplete=incomplete,
                stale=stale, pending_count=len(queue),
            )


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_four_frames_against_event_loop(dtype, nenv):
    rng = np.random.default_rng(8431)
    shape = nenv, 3, 17
    values = rng.normal(size=(*shape, 4)).astype(dtype)
    present = rng.random(values.shape) > 0.07
    generation = rng.integers(0, 2, shape)
    sequence = rng.integers(0, 6, shape)
    sample = sequence.copy()
    arrival = sample + rng.integers(0, 8, shape)
    table = values, present, generation, sequence, sample, arrival
    times = np.array([1, 4, 7, 13])[:, None] + np.arange(nenv) % 3
    resets = [[], list(range(1, nenv, 4)), list(range(0, nenv, 3)), []]
    timeout = [0, 4, 10]
    results = []
    state = None
    for field in table:
        field.flags.writeable = False
    for clock, ids in zip(times, resets, strict=True):
        state = observation_packet_view(*table, clock, timeout, state, reset_ids=ids)
        assert state.observation.dtype == dtype
        assert state.observation.shape == (nenv, 3, 4)
        assert state.timed_out.dtype == np.bool_
        results.append(state)
    for frame, key, episode, expected in _events(table, times, resets, timeout):
        result = results[frame]
        assert result.generation[key[0]] == episode
        for name, ref in expected.items():
            np.testing.assert_array_equal(getattr(result, name)[key], ref, err_msg=f'{frame} {key} {name}')


def test_invalid_inputs(dtype):
    table = _reference_table(dtype, [0], [1])
    with pytest.raises(IndexError, match='reset_ids'):
        observation_packet_view(*table, 1, 1, reset_ids=[1])
    with pytest.raises(ValueError, match='sample_time'):
        observation_packet_view(*_reference_table(dtype, [0], [1], 2), 1, 1)
    with pytest.raises(ValueError, match='timeout'):
        observation_packet_view(*table, 1, -1)
    state = observation_packet_view(*table, 1, 1)
    with pytest.raises(ValueError, match='state'):
        observation_packet_view(*_reference_table(dtype, [0, 1], [1, 2]), 2, 1, state)
