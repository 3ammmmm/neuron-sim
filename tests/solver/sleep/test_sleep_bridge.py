"""Sleep bridges against an independent graph traversal, then both physical execution paths against the reference.

The kernel tests compare the NKI simulator and the trn2 compiled program with the frame-local float32 reference.
"""

import subprocess
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.solver.sleep.sleep_bridge import reference as sleep_bridge
from neuron_sim.solver.sleep.sleep_bridge.reference import run as reference
from tests.support import compiled
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _reference(body_island, dynamic, quiet_time, asleep, edges, valid, wake, reset):
    nenv, nbody = dynamic.shape
    counts = np.zeros(nenv, np.int32)
    labels = np.full(dynamic.shape, -1, np.int32)
    members = np.zeros((nenv, nbody, nbody), bool)
    clocks = np.zeros_like(quiet_time)
    shared = np.zeros_like(quiet_time)
    sleeping, active, propagated, first = (np.zeros_like(dynamic) for _ in range(4))
    for env in range(nenv):
        graph = {body: [] for body in range(nbody) if dynamic[env, body]}
        leaders = {}
        for body in graph:
            label = body_island[env, body]
            if label >= 0:
                leader = leaders.setdefault(label, body)
                graph[leader].append(body)
                graph[body].append(leader)
        for left, right in edges[env, valid[env]]:
            if left in graph and right in graph:
                graph[left].append(right)
                graph[right].append(left)
        seen = set()
        for start in graph:
            if start in seen:
                continue
            stack = [start]
            group = []
            while stack:
                body = stack.pop()
                if body not in seen:
                    seen.add(body)
                    group.append(body)
                    stack.extend(graph[body])
            slot = counts[env]
            counts[env] += 1
            frozen = [body for body in group if asleep[env, body]]
            excited = any(wake[env, body] for body in group)
            event = not reset[env] and (excited or 0 < len(frozen) < len(group))
            stays_asleep = not reset[env] and not excited and len(frozen) == len(group)
            if not reset[env] and not event:
                clocks[env, slot] = min(quiet_time[env, body] for body in group)
            for body in group:
                labels[env, body] = slot
                members[env, slot, body] = True
                shared[env, body] = clocks[env, slot]
                sleeping[env, body] = stays_asleep
                active[env, body] = not stays_asleep
                propagated[env, body] = event
                first[env, body] = event and body in frozen
    return counts, labels, members, clocks, shared, sleeping, active, propagated, first


def _check(labels, dynamic, timers, asleep, edges, valid, wake, reset=None):
    args = labels, dynamic, timers, asleep, edges, valid, wake
    expected = _reference(*args, np.zeros(len(labels), bool) if reset is None else reset)
    inputs = args if reset is None else (*args, reset)
    for field in inputs:
        field.setflags(write=False)
    result = sleep_bridge.run(*args, reset=reset)
    for actual, want in zip(result, expected, strict=True):
        np.testing.assert_array_equal(actual, want, strict=True)
    return result


@pytest.mark.parametrize('source', ['none', 'active', 'external', 'both'])
def test_reference_chain(dtype, source):
    labels = np.array([[71, 71, 9, 9, 36, 36, -1, -1]])
    timers = np.array([[8, 7, 3, 5, 4, 6, 2, 9]], dtype)
    dynamic = np.ones_like(labels, bool)
    asleep = dynamic.copy()
    wake = np.zeros_like(dynamic)
    if source in ('active', 'both'):
        asleep[0, :2] = False
    if source in ('external', 'both'):
        wake[0, 0] = True
    edges = np.array([[[6, 5], [3, 4], [1, 2], [2, 1], [3, 3], [3, 4]]])
    valid = np.ones(edges.shape[:2], bool)
    for links in (edges, edges[:, ::-1, ::-1]):
        result = _check(labels, dynamic, timers, asleep, links, valid, wake)
        assert result.nisland[0] == 2
        np.testing.assert_array_equal(result.quiet_time[0], [2 if source == 'none' else 0] * 7 + [9])
        assert result.first_awake[0, 6] == (source != 'none')
        assert not result.first_awake[0, 7]


def test_disconnect_then_reconnect(dtype):
    labels = np.array([[4, 4, 2, 2, 5, 5]])
    timers = np.array([[6, 6, 8, 8, 4, 4]], dtype)
    dynamic = np.ones_like(labels, bool)
    asleep = dynamic.copy()
    edges = np.array([[[1, 2], [3, 4]]])
    for frame, (links, transitions) in enumerate([
        ([True, True], [False] * 6),
        ([False, True], [True, True, False, False, False, False]),
        ([True, True], [False, False, True, True, True, True]),
    ]):
        wake = np.zeros_like(dynamic)
        wake[0, 0] = frame == 1
        result = _check(labels, dynamic, timers, asleep, edges, np.array([links]), wake)
        np.testing.assert_array_equal(result.first_awake[0], transitions)
        timers, asleep = result.quiet_time, result.asleep
        if frame == 1:
            np.testing.assert_array_equal(timers[0], [0, 0, 4, 4, 4, 4])


def test_fixed_does_not_relay(dtype):
    labels = np.array([[-1, 1, 1, 8, 8]])
    dynamic = np.array([[True, False, True, True, True]])
    timers = np.array([[5, np.nan, 4, 3, 2]], dtype)
    edges = np.array([[[0, 1], [1, 2], [1, 3], [-99, 500]]])
    wake = np.array([[True, True, False, False, False]])
    result = _check(labels, dynamic, timers, np.ones_like(dynamic), edges, np.array([[1, 1, 1, 0]], bool), wake)
    np.testing.assert_array_equal(result.quiet_time[0], [0, 0, 4, 2, 2])


def test_local_reset_and_repeated_excitation(dtype):
    labels = np.tile([0, 1, 2, 3], (3, 1))
    dynamic = np.ones_like(labels, bool)
    timers = np.tile(np.array([8, 3, 7, 6], dtype), (3, 1))
    edges = np.tile([[0, 1], [2, 3]], (3, 1, 1))
    valid = np.ones((3, 2), bool)
    wake = labels == 1
    reset = np.array([False, True, False])
    result = _check(labels, dynamic, timers, dynamic.copy(), edges, valid, wake, reset)
    np.testing.assert_array_equal(result.quiet_time, [[0, 0, 6, 6], [0] * 4, [0, 0, 6, 6]])
    assert not result.first_awake[1].any()
    again = _check(labels, dynamic, result.quiet_time, result.asleep, edges, valid, wake)
    assert not again.first_awake.any()
    assert again.wake[:, :2].all()


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_batched_trajectory(dtype, nenv):
    rng = np.random.default_rng(4200 + nenv)
    shape = (nenv, 17)
    dynamic = rng.random(shape) > 0.15
    timers = rng.random(shape, dtype=dtype)
    asleep = rng.random(shape) < 0.8
    for frame in range(3):
        labels = rng.integers(-3, 13, shape).clip(min=-1)
        edges = rng.integers(0, shape[1], (nenv, 12, 2), dtype=np.int32)
        valid = rng.random(edges.shape[:2]) < 0.55
        edges[~valid] = -100
        wake = rng.random(shape) < 0.08
        reset = np.arange(nenv) % 11 == frame + 1
        result = _check(labels, dynamic, timers, asleep, edges, valid, wake, reset)
        order = rng.permutation(valid.shape[1])
        _check(labels, dynamic, timers, asleep, edges[:, order], valid[:, order], wake, reset)
        timers, asleep = result.quiet_time, result.asleep


@pytest.mark.parametrize('nbody', [0, 1, 5])
def test_no_edges(dtype, nbody):
    labels = np.full((2, nbody), -1, np.int32)
    dynamic = np.ones_like(labels, bool)
    dynamic[0] = False
    timers = np.ones(labels.shape, dtype)
    _check(labels, dynamic, timers, dynamic.copy(), np.empty((2, 0, 2), int), np.empty((2, 0), bool), ~dynamic)


@pytest.mark.parametrize('endpoint', [-1, 2])
def test_invalid_live_endpoint(dtype, endpoint):
    labels = np.array([[0, 1]])
    dynamic = np.ones_like(labels, bool)
    with pytest.raises(ValueError, match='endpoint'):
        sleep_bridge.run(labels, dynamic, np.ones(labels.shape, dtype), dynamic,
                         np.array([[[0, endpoint]]]), np.array([[True]]), ~dynamic)


def _compiled(program, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv

    compile_trn2 = compiled.namespace()['compile_trn2']
    package = Path(find_spec('neuronxcc').origin).parent
    driver = package / 'starfish/bin/walrus_driver'
    tables = package / 'pwp/pwp_bin_trainium/act_info.json'
    work = folder / 'sg00'
    outputs = [work / f'value_output_{index}-birsim.npy' for index in range(len(program.writes))]
    graph = None

    def launch(*batch):
        nonlocal graph
        if graph is None:
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
                neff, result = compile_trn2(program.function, *batch, artifacts_dir=str(folder), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
            graph, = work.glob('bir_debug.*after-hbm_usage*.json')
            stats = resources(folder)
            assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
            assert stats['instructions']['DMA'] == program.instructions['DMA']
            return result
        for name, tile in zip(program.reads, batch, strict=True):
            np.save(work / f'{name}.npy', tile)
        for path in outputs:
            path.unlink()
        subprocess.run([driver, '-i', graph, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}',
                        f'--act-root-json={tables}'], cwd=work, check=True)
        return tuple(np.load(path) for path in outputs)

    return launch


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def execute(request, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.sleep.sleep_bridge import kernel
    from tests.support import kernel_contract_checks as _testing

    SPEC = kernel.Spec(8, 7)
    program = kernel.build(SPEC)
    assert 0 < program.sbuf_peak <= _conv.CAPACITY
    if request.param == 'nki':
        def launch(*batch):
            with _testing.simulator_only():
                return program.simulate_batch(*batch)
    else:
        launch = _compiled(program, tmp_path_factory.mktemp('bridge'))

    def check(*args, reset=None):
        spec, data = kernel.bind(*args, reset=reset)
        assert spec == SPEC
        batches = [launch(*batch) for batch in program.batches(data)]
        assert len(batches) == (data.nenv + 127) // 128
        expected = reference(*args, reset=reset)
        assert program.writes == expected._fields
        actual = {}
        for name, parts, target in zip(program.writes, zip(*batches, strict=True), expected, strict=True):
            dtype = np.float32 if target.dtype == np.float32 else np.int32
            assert all(part.dtype == dtype and part.shape[:2] == (128, 1) for part in parts)
            values = np.concatenate(parts)[:data.nenv].reshape(target.shape)
            np.testing.assert_array_equal(values, target.astype(dtype), strict=True, err_msg=name)
            actual[name] = values.astype(target.dtype, copy=False)
        return kernel.SleepBridge(**actual)

    return check


def _chain(nenv):
    labels = np.tile([71, 71, 9, 9, 36, 36, -1, -1], (nenv, 1))
    dynamic = np.ones_like(labels, bool)
    timers = np.tile(np.array([8, 7, 3, 5, 4, 6, 2, 9], np.float32), (nenv, 1))
    edges = np.tile([[6, 5], [3, 4], [1, 2], [2, 1], [3, 3], [3, 4], [-99, 500]], (nenv, 1, 1))
    valid = np.ones(edges.shape[:2], bool)
    valid[:, -1] = False
    return labels, dynamic, timers, dynamic.copy(), edges, valid, np.zeros_like(dynamic)


@pytest.mark.parametrize('source', ['quiet', 'mixed', 'external', 'both'])
def test_kernel_chain(execute, source):
    labels, dynamic, timers, asleep, edges, valid, wake = _chain(1)
    asleep[:, :2] = source not in ('mixed', 'both')
    wake[:, 0] = source in ('external', 'both')
    for links, mask in ((edges, valid), (edges[:, ::-1, ::-1], valid[:, ::-1])):
        result = execute(labels, dynamic, timers, asleep, links, mask, wake)
        assert result.nisland[0] == 2
        assert result.first_awake[0, 6] == (source != 'quiet')
        assert not result.first_awake[0, 7]
        assert result.quiet_time[0, 0] == (2 if source == 'quiet' else 0)


def test_reconnect(execute):
    labels, dynamic, timers, asleep, edges, valid, wake = _chain(7)
    for frame in range(4):
        valid[:, 2:4] = frame != 1
        wake[:, 0] = frame == 1
        result = execute(labels, dynamic, timers, asleep, edges, valid, wake)
        timers, asleep = result.quiet_time, result.asleep
        assert result.first_awake[0].sum() == (0, 2, 5, 0)[frame]
        assert result.nisland[0] == (3 if frame == 1 else 2)


def test_fixed_barrier(execute):
    labels, dynamic, timers, asleep, edges, valid, wake = _chain(7)
    dynamic[:, 3] = False
    timers[:, 3] = np.nan
    wake[:, [0, 3]] = True
    valid[:, -1] = False
    edges[:, -1] = [2, 6]
    result = execute(labels, dynamic, timers, asleep, edges, valid, wake)
    np.testing.assert_array_equal(result.active[0], [1, 1, 1, 0, 0, 0, 0, 0])


def test_wide_labels(execute):
    labels, dynamic, timers, asleep, edges, valid, wake = _chain(7)
    labels[:] = [2**54, 2**54 + 1, 2**54, -1, -1, 0, 65536, 2**32]
    valid.fill(False)
    wake[:, 2] = True
    result = execute(labels, dynamic, timers, asleep, edges, valid, wake)
    np.testing.assert_array_equal(result.body_island[0], [0, 1, 0, 2, 3, 4, 5, 6])


def test_reset_and_repeat(execute):
    args = _chain(7)
    args[-1][:, 6] = True
    reset = np.arange(7) % 2 == 0
    first = execute(*args, reset=reset)
    assert not first.first_awake[reset].any() and first.active[reset].all()
    again = execute(args[0], args[1], first.quiet_time, first.asleep, *args[4:])
    assert again.wake[:, :7].all() and not again.first_awake.any()


def test_tail(execute):
    rng = np.random.default_rng(142)
    labels, dynamic, timers, asleep, edges, valid, wake = _chain(129)
    dynamic[:] = rng.random(dynamic.shape) > .18
    dynamic[0] = False
    dynamic[-1] = True
    timers[:] = rng.random(timers.shape, dtype=np.float32)
    for frame in range(3):
        labels[:] = rng.integers(-1, 6, labels.shape)
        edges[:] = rng.integers(0, 8, edges.shape)
        valid[:] = rng.random(valid.shape) < .6
        wake[:] = rng.random(wake.shape) < .13
        reset = np.arange(129) % 11 == frame
        result = execute(labels, dynamic, timers, asleep, edges, valid, wake, reset=reset)
        assert result.nisland[0] == 0 < result.nisland[-1]
        timers, asleep = result.quiet_time, result.asleep


def test_full_path(execute):
    labels, dynamic, timers, asleep, edges, valid, wake = _chain(1)
    labels.fill(-1)
    edges[0] = [[7, 4], [4, 1], [1, 6], [6, 0], [0, 5], [5, 3], [3, 2]]
    valid.fill(True)
    wake[0, 2] = True
    assert execute(labels, dynamic, timers, asleep, edges, valid, wake).first_awake.all()


def test_nonfinite_clocks(execute):
    labels, dynamic, timers, asleep, edges, valid, wake = _chain(7)
    timers[:, 1] = np.nan
    timers[:, 7] = np.inf
    wake[1, 6] = True
    timers[2, 7] = -np.inf
    result = execute(labels, dynamic, timers, asleep, edges, valid, wake)
    assert np.isnan(result.quiet_time[0, :7]).all()
    assert not result.quiet_time[1, :7].any()


@pytest.mark.simulator
@pytest.mark.parametrize('nbody', [0, 1, 5])
def test_nki_no_edges(nbody):
    from neuron_sim.solver.sleep.sleep_bridge import kernel
    from tests.support import kernel_contract_checks as _testing

    labels = np.full((3, nbody), -1, np.int32)
    dynamic = np.ones_like(labels, bool)
    dynamic[0] = False
    args = (labels, dynamic, np.ones(labels.shape, np.float32), dynamic, np.empty((3, 0, 2), np.int32),
            np.empty((3, 0), bool), ~dynamic)
    with _testing.simulator_only():
        result = kernel.run(*args, G=2)
    for actual, expected in zip(result, reference(*args), strict=True):
        np.testing.assert_array_equal(actual, expected, strict=True)
