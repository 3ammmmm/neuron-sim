"""Event replay and hand-calculated lease transitions.

Replay identical sparse command streams against two independent histories.
"""

import subprocess
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.runtime import launcher
from neuron_sim.actuation.core.view_control_ownership.reference import ControlCommand, ControlOwnership
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def replay(safe, frames):
    nenv, ngroup = safe.shape[:2]
    episodes = [[] for _ in range(nenv)]
    history = {}
    for ticks, resets, commands in frames:
        for env in resets:
            episodes[env].append(ticks[env])
        ctrl = safe.copy()
        source = np.full((nenv, ngroup), -1, np.int64)
        priority = np.zeros_like(source)
        expires = np.zeros_like(source)
        reasons = [None] * len(commands)
        for env in range(nenv):
            generation = len(episodes[env])
            for group in range(ngroup):
                log = history.setdefault((env, generation, group), [])
                incumbent = next((event for event, won in reversed(log) if won), None)
                if incumbent and incumbent.expires <= ticks[env]:
                    incumbent = None
                valid = []
                for pos, cmd in enumerate(commands):
                    if cmd.env_id != env or cmd.group != group:
                        continue
                    if cmd.generation != generation:
                        reasons[pos] = 'generation'
                    elif cmd.expires <= ticks[env]:
                        reasons[pos] = 'expired'
                    else:
                        valid.append((pos, cmd))
                candidates = []
                for pos, cmd in sorted(valid, key=lambda pair: -pair[1].sequence):
                    if any(old.source == cmd.source and old.sequence >= cmd.sequence for old, won in log):
                        reasons[pos] = 'stale'
                    else:
                        candidates.append((pos, cmd))
                        log.append((cmd, False))
                if incumbent and all(cmd.source != incumbent.source for pos, cmd in candidates):
                    candidates.append((None, incumbent))
                if not candidates:
                    continue
                best = max(cmd.priority for pos, cmd in candidates)
                tied = [cmd for pos, cmd in candidates if cmd.priority == best]
                chosen = min(tied, key=lambda cmd: cmd.source)
                for cmd in tied:
                    if incumbent and cmd.source == incumbent.source:
                        chosen = cmd
                for pos, cmd in candidates:
                    if pos is None:
                        continue
                    if cmd is chosen:
                        log.append((cmd, True))
                        reasons[pos] = 'accepted'
                    else:
                        reasons[pos] = 'lower_priority' if cmd.priority < best else 'tie'
                ctrl[env, group] = chosen.ctrl
                source[env, group] = chosen.source
                expires[env, group] = chosen.expires
                priority[env, group] = chosen.priority
        yield ctrl, source, priority, expires, np.array(list(map(len, episodes))), tuple(reasons)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_event_replay(dtype, nenv):
    rng = np.random.default_rng(3500 + nenv)
    safe = rng.normal(size=(nenv, 3, 2)).astype(dtype)
    state = ControlOwnership(safe, 4)
    generation = np.zeros(nenv, np.int64)
    ticks = np.zeros(nenv, np.int64)
    frames = []
    for frame in range(12):
        ticks += rng.integers(1, 4, nenv)
        resets = {3: [nenv - 1], 4: [nenv - 1], 7: list(range(0, nenv, 3))[::-1]}.get(frame, [])
        generation[resets] += 1
        ticks[resets] = 0
        commands = []
        for env in range(nenv):
            for group, src, seq, rank, duration in rng.integers([0, 0, 0, -2, 0], [3, 4, 7, 3, 7], (5, 5)):
                commands.append(ControlCommand(env, group, src, generation[env], seq, rank, ticks[env] + duration,
                                               rng.normal(size=2).astype(dtype)))
        for env in resets:
            commands.append(ControlCommand(env, 0, 0, generation[env] - 1, 99, 99, 99, safe[env, 0]))
        rng.shuffle(commands)
        frames.append((ticks.copy(), resets, commands))
    for (now, ids, batch), expected in zip(frames, replay(safe, frames), strict=True):
        result = state.step(now, batch, reset_ids=ids)
        assert result.reason == expected[-1]
        for actual, reference in zip(result[:-1], expected[:-1], strict=True):
            np.testing.assert_array_equal(actual, reference, strict=True)


def bid(dtype, source, seq, priority, expiry, value, generation=0):
    return ControlCommand(0, 0, source, generation, seq, priority, expiry, dtype(value))


def check(result, value, source, priority, expiry, *reasons):
    assert result.ctrl.item() == value
    assert result.source.item() == source
    assert result.priority.item() == priority
    assert result.expires.item() == expiry
    assert result.reason == reasons


@pytest.mark.parametrize('reverse', [False, True])
def test_ties_renew_preempt_and_release(dtype, reverse):
    state = ControlOwnership(np.array([[-7]], dtype), 3)
    pair = [bid(dtype, 2, 50, -1, 20, 20), bid(dtype, 1, 0, -1, 3, 10)]
    result = state.step(0, pair[::-1] if reverse else pair)
    check(result, 10, 1, -1, 3, *(['accepted', 'tie'] if reverse else ['tie', 'accepted']))
    check(state.step(1, [bid(dtype, 0, 0, -1, 20, 5)]), 10, 1, -1, 3, 'tie')
    check(state.step(2, [bid(dtype, 1, 1, 2, 7, 11), bid(dtype, 0, 1, 2, 20, 6)]),
          11, 1, 2, 7, 'accepted', 'tie')
    check(state.step(3), 11, 1, 2, 7)
    check(state.step(4, [bid(dtype, 2, 51, 3, 5, 21)]), 21, 2, 3, 5, 'accepted')
    check(state.step(5), -7, -1, 0, 0)
    check(state.step(6, [bid(dtype, 1, 2, -3, 8, 12)]), 12, 1, -3, 8, 'accepted')
    check(state.step(8, [bid(dtype, 0, 2, -9, 9, 8)]), 8, 0, -9, 9, 'accepted')


def test_old_sequence_never_overwrites(dtype):
    state = ControlOwnership(np.zeros((1, 1), dtype), 2)
    newest = bid(dtype, 0, 9, 1, 4, 9)
    old = bid(dtype, 0, 8, 100, 30, 8)
    check(state.step(0, [newest]), 9, 0, 1, 4, 'accepted')
    check(state.step(1, [old]), 9, 0, 1, 4, 'stale')
    check(state.step(2, [newest]), 9, 0, 1, 4, 'stale')
    check(state.step(3, [bid(dtype, 1, 5, 0, 10, 3)]), 9, 0, 1, 4, 'lower_priority')
    check(state.step(4, [old, bid(dtype, 1, 4, 5, 10, 1)]), 0, -1, 0, 0, 'stale', 'stale')


def test_same_source_batch_and_expired_packets(dtype):
    state = ControlOwnership(np.zeros((1, 1), dtype), 1)
    packets = [bid(dtype, 0, seq, rank, expiry, rank) for seq, rank, expiry in
               [(1, 8, 7), (3, 1, 6), (2, 9, 7), (3, 10, 7), (20, 12, 3)]]
    check(state.step(3, packets), 1, 0, 1, 6, 'stale', 'accepted', 'stale', 'stale', 'expired')
    check(state.step(4, [bid(dtype, 0, 4, 2, 9, 2)]), 2, 0, 2, 9, 'accepted')


def test_generation_and_snapshot_isolation(dtype):
    safe = np.full((1, 1), -6, dtype)
    state = ControlOwnership(safe, 1)
    safe.fill(100)
    cmd = bid(dtype, 0, 5, 7, 20, 6)
    snap = state.step(10, [cmd])
    snap.ctrl.fill(99)
    snap.source.fill(-1)
    check(state.step(11), 6, 0, 7, 20)
    fresh = bid(dtype, 0, 0, 1, 1, 4, generation=1)
    check(state.step(0, [cmd, fresh], reset_ids=[0]), 4, 0, 1, 1, 'generation', 'accepted')
    check(state.step(1), -6, -1, 0, 0)


@pytest.mark.parametrize('field,bad', [('source', -1), ('sequence', -1), ('group', 1), ('ctrl', np.nan)])
def test_invalid_batch_is_atomic(dtype, field, bad):
    state = ControlOwnership(np.zeros((1, 1), dtype), 1)
    original = bid(dtype, 0, 1, 2, 5, 7)
    state.step(2, [original])
    invalid = original._replace(**{field: dtype(bad) if field == 'ctrl' else bad})
    with pytest.raises((ValueError, IndexError)):
        state.step(0, [original, invalid], reset_ids=[0])
    with pytest.raises(ValueError, match='backwards'):
        state.step(1)
    check(state.step(3, [original]), 7, 0, 2, 5, 'stale')


MAX = (1 << 63) - 1
BASE = 1 << 56
CASES = ('contention', 'tie', 'handover', 'sequence', 'invalid', 'reset', 'wide', 'random')


def _frames(case, nenv):
    rng = np.random.default_rng(135 + nenv)
    generation = np.zeros(nenv, np.int64)
    if case == 'reset':
        generation[-1] = (1 << 48) - 1
    ticks = np.full(nenv, BASE if case == 'wide' else 0, np.int64)
    for frame in range(3):
        ticks += 1
        reset = []
        if case in ('reset', 'random') and frame:
            reset = list(range(nenv - 1, -1, -frame * 3))
            generation[reset] += 1
            ticks[reset] = 0
        commands = []
        for env in range(nenv):
            group = env % 2
            epoch = int(generation[env])
            now = int(ticks[env])

            def bid(src, seq, priority, until=10, *, gen=epoch, target=group, row=env, step=frame, batch=commands):
                payload = np.array([len(batch) + .25, -row - step - .5], np.float32)
                batch.append(ControlCommand(row, target, src, gen, seq, priority, until, payload))

            if case == 'contention':
                for src in (2, 0, 1):
                    bid(src, frame, (src + frame + env) % 3 - 5)
                    bid(src, frame, -src, target=1 - group)
            elif case == 'tie':
                bid(2, frame, 5 if frame < 2 else 4)
                bid(1, frame, 5 if frame else 3)
                bid(0, frame, 5 if frame else 3)
            elif case == 'handover':
                if not frame:
                    bid(2, 1, 9, 2)
                    bid(0, 4, 8, 9)
                elif frame == 1:
                    bid(0, 4, 99)
                    bid(1, 0, -1, 3)
            elif case == 'sequence':
                for seq, priority in (((5, 0), (7, 1), (7, 6)), ((9, 3), (8, 9), (6, 10)), ((9, 9),))[frame]:
                    bid(1, seq, priority)
                bid(2, frame, 2)
            elif case == 'invalid':
                bid(0, 100, 9, now, gen=1)
                bid(0, 90, 9, now)
                bid(0, frame, 1, now + 1)
                bid(1, frame, 2, now + 2, gen=1)
            elif case == 'reset':
                bid(2, 10, 5, gen=0)
                bid(0, 0, 2, gen=epoch)
                bid(1, 1, 3, target=1 - group, gen=1)
            elif case == 'wide':
                bid(0, BASE + frame, -1 << 63, MAX)
                bid(1, MAX - 2 + frame, BASE + frame, now + 1)
                bid(2, BASE + 1, BASE + 1, MAX)
                bid(2, BASE, MAX, MAX)
                bid(0, MAX, -1 << 63, MAX, target=1 - group)
            else:
                for target in range(2):
                    for src in range(3):
                        for _ in range(rng.integers(4)):
                            bid(src, rng.integers(8), rng.integers(-2, 3), now + rng.integers(4),
                                gen=epoch + int(rng.random() < .15), target=target)
        if case == 'random':
            rng.shuffle(commands)
        yield ticks.copy(), commands, reset


def _check(case, nenv, replay=None):
    from neuron_sim.actuation.core.view_control_ownership import kernel

    SPEC = kernel.OwnershipSpec(2, 3, 2, 3)
    safe = np.arange(nenv * 4, dtype=np.float32).reshape(nenv, 2, 2) - 1000
    reference = ControlOwnership(safe, SPEC.sources)
    state = kernel.ControlOwnership(safe, SPEC.sources, slots=SPEC.slots)
    if case == 'reset':
        reference._generation[-1] = state._generation[-1] = (1 << 48) - 1
    for frame, (now, commands, reset) in enumerate(_frames(case, nenv)):
        expected = reference.step(now, commands, reset_ids=reset)
        with patch.object(ControlOwnership, 'step', side_effect=AssertionError('reference called by kernel')):
            if replay is None:
                actual = state.step(now, commands, reset_ids=reset)
                info = launcher.last_run()
                assert (info['executed'] == 'simulator'
                        and info['kernel_module'] == ops.label('view_control_ownership', 'kernel'))
                assert info['instructions']['DMA'] == 16 * ((nenv + 127) // 128)
            else:
                bound, addresses = state.bind(now, commands, reset_ids=reset)
                assert state.spec == SPEC
                actual = state.commit(replay(bound), addresses)
        assert actual.reason == expected.reason
        for name in expected._fields[:-1]:
            assert_array_equal(getattr(actual, name), getattr(expected, name), strict=True,
                               err_msg=f'{case} frame={frame} {name}')
        assert_array_equal(state._sequence, reference._sequence, strict=True)
        if nenv == 1 and case == 'tie':
            assert actual.source[0, 0] == (2, 2, 0)[frame]
        if nenv == 1 and case == 'handover':
            assert actual.reason == (('accepted', 'lower_priority'), ('stale', 'accepted'), ())[frame]
            assert actual.source[0, 0] == (2, 1, -1)[frame]


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_nki_history(case, nenv):
    _check(case, nenv)


@pytest.fixture(scope='module')
def compiled(tmp_path_factory):
    from nki import _config

    from neuron_sim.actuation.core.view_control_ownership import kernel
    from neuron_sim.runtime import conv as _conv
    from tests.support import compiled

    SPEC = kernel.OwnershipSpec(2, 3, 2, 3)
    folder = tmp_path_factory.mktemp('ownership')
    program = kernel.build(SPEC)
    state = kernel.ControlOwnership(np.zeros((1, 2, 2), np.float32), 3, slots=3)
    data, _ = state.bind(0)
    initial = next(program.batches(data))
    compile_trn2 = compiled.namespace()['compile_trn2']
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, first = compile_trn2(program.function, *initial, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    stats = resources(folder)
    assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    assert stats['instructions']['DMA'] == program.instructions['DMA'] == 16
    work = folder / 'sg00'
    graph, = work.glob('bir_debug.*after-hbm_usage*.json')
    driver = Path(find_spec('neuronxcc').origin).parent / 'starfish/bin/walrus_driver'
    outputs = [work / f'value_output_{index}-birsim.npy' for index in range(len(program.writes))]

    def execute(batch):
        for name, value in zip(program.reads, batch, strict=True):
            np.save(work / f'{name}.npy', value)
        for path in outputs:
            path.unlink()
        subprocess.run([driver, '-i', graph, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}',
                        f'--act-root-json={(work / "act_info.json").resolve()}'], cwd=work, check=True, timeout=30)
        return tuple(np.load(path) for path in outputs)

    for actual, expected in zip(execute(initial), first, strict=True):
        assert_array_equal(actual, expected, strict=True)

    def replay(bound):
        batches = [execute(batch) for batch in program.batches(bound)]
        fields = {}
        for name, parts in zip(program.writes, zip(*batches, strict=True), strict=True):
            host = getattr(bound, name)
            fields[name] = np.concatenate(parts)[:bound.nenv].reshape(host.shape)
            assert fields[name].dtype == host.dtype
        return bound.replace(**fields)

    return replay


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_trn2_history(compiled, case, nenv):
    _check(case, nenv, compiled)


@pytest.mark.simulator
def test_nki_grow_mailbox_and_snapshot():
    from neuron_sim.actuation.core.view_control_ownership import kernel

    safe = np.zeros((1, 1), np.float32)
    state = kernel.ControlOwnership(safe, 1)
    first = state.step(0, [ControlCommand(0, 0, 0, 0, seq, 1, 2, np.float32(seq)) for seq in (2, 3, 0, 1)])
    assert first.reason == ('stale', 'accepted', 'stale', 'stale')
    state.step(2)
    assert first.ctrl.item() == 3
    assert state.step(3).source.item() == -1
