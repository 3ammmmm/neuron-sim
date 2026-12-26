"""Independent mass-moment and fixed-layout checks for SPH adaptation, then the kernel against the reference.

The kernel cases run identical dynamic SPH frames through both NKI execution levels.
"""

import subprocess
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.sph.core.sph_split_merge.reference import sph_split_merge
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def scene(dtype, ids, capacity, environments=1):
    shape = environments, capacity
    count = len(ids)
    valid = np.broadcast_to(np.arange(capacity) < count, shape).copy()
    particle_id = np.full(shape, 777)
    particle_id[:, :count] = ids
    state = dict(valid=valid, particle_id=particle_id, material_id=np.where(valid, 3, 91),
                 next_id=np.full(environments, 1000))
    for name, width in [('pos', 3), ('vel', 3), ('mass', 0), ('temperature', 0),
                        ('smoothing_length', 0), ('material_params', 2)]:
        values = np.full((*shape, width) if width else shape, np.nan, dtype)
        values[valid] = 1
        state[name] = values
    state['pos'][valid] = [2, -3, 0.5]
    state['vel'][valid] = [-1, 2, 3]
    state['temperature'][valid] = 304
    state['material_params'][valid] = [0.25, 5]
    return state


def check(actual, reference, dtype):
    if dtype == np.float64:
        np.testing.assert_array_equal(actual, reference)
    else:
        reference = np.asarray(reference, np.float64)
        error = np.abs(np.asarray(actual, np.float64) - reference)
        ratio = np.max(error / (16 * np.finfo(np.float32).eps * (np.abs(reference) + 1)), initial=0)
        assert ratio <= 1


def moments(state, env):
    rows = []
    for slot in np.flatnonzero(state['valid'][env]):
        key = env, slot
        velocity = state['vel'][key].astype(float)
        specific = [1, *state['pos'][key], *velocity, state['temperature'][key],
                    *state['material_params'][key], velocity @ velocity / 2]
        rows.append(float(state['mass'][key]) * np.array(specific, float))
    return np.sum(rows, axis=0) if rows else np.zeros(11)


def run(state, requests, expected, mask=None, split_count=2):
    snapshot = {name: values.copy() for name, values in state.items()}
    environments = len(state['valid'])
    dtype = state['pos'].dtype
    pairs = np.asarray(requests, np.int64).reshape(-1, 2)
    pairs = np.broadcast_to(pairs, (environments, *pairs.shape))
    enabled = np.broadcast_to(True if mask is None else mask, pairs.shape[:2])
    with np.errstate(all='raise'):
        result = sph_split_merge(**state, request=pairs, request_valid=enabled, split_count=split_count)
    expected = np.broadcast_to(expected, enabled.shape)
    np.testing.assert_array_equal(result['status'], expected)
    np.testing.assert_array_equal(result['neighbors_dirty'], (expected == 1).any(axis=1))
    np.testing.assert_array_equal(result['overflow'], (expected == 5).any(axis=1))
    delta = result['kinetic_delta']
    assert delta.shape == enabled.shape and delta.dtype == dtype
    np.testing.assert_array_equal(delta[(expected != 1) | (pairs[..., 1] == -1)], 0)
    active = result['valid']
    for name, original in snapshot.items():
        np.testing.assert_array_equal(state[name], original)
        values = result[name]
        assert values.shape == original.shape and values.dtype == original.dtype
        if name != 'next_id':
            np.testing.assert_array_equal(values[~active], -1 if name in ('particle_id', 'material_id') else 0)
        if name not in ('valid', 'next_id'):
            unchanged = state['valid'] & ~result['neighbors_dirty'][:, None]
            np.testing.assert_array_equal(values[unchanged], original[unchanged])
    for env in range(environments):
        ids = result['particle_id'][env, active[env]]
        assert len(np.unique(ids)) == len(ids)
        assert np.all((ids >= 0) & (ids < result['next_id'][env]))
        before, after = moments(state, env), moments(result, env)
        check(after[:-1], before[:-1], dtype)
        check(delta[env].sum(dtype=float), after[-1] - before[-1], dtype)
    return result


def advance(state, result):
    return {name: result[name] for name in state}


def test_round_trip(dtype):
    state = scene(dtype, [42], 2)
    state['mass'][0, 0] = 7
    children = run(state, [(42, -1)], [1])
    np.testing.assert_array_equal(children['particle_id'], [[42, 1000]])
    np.testing.assert_array_equal(children['pos'][0], [[1.75, -3, 0.5], [2.25, -3, 0.5]])
    np.testing.assert_array_equal(children['mass'], [[3.5, 3.5]])
    check(children['smoothing_length'], 1 / np.cbrt(2.), dtype)
    merged = run(advance(state, children), [(1000, 42)], [1])
    for name in state.keys() - {'next_id', 'smoothing_length'}:
        np.testing.assert_array_equal(merged[name][0, 0], state[name][0, 0])
    radius = float(children['smoothing_length'][0, 0])
    check(merged['smoothing_length'][0, 0], np.cbrt(2 * radius**3), dtype)
    np.testing.assert_array_equal(merged['next_id'], [1001])
    again = run(advance(state, merged), [(42, -1), (1000, -1), (1001, -1)], [1, 2, 2])
    np.testing.assert_array_equal(again['particle_id'], [[42, 1001]])


@pytest.mark.parametrize('capacity', [1, 7, 8])
def test_reference_octants_atomic(dtype, capacity):
    state = scene(dtype, [8], capacity)
    result = run(state, [(8, -1)], [1 if capacity == 8 else 5], split_count=8)
    if capacity < 8:
        np.testing.assert_array_equal(result['valid'], state['valid'])
        np.testing.assert_array_equal(result['next_id'], [1000])
        return
    np.testing.assert_array_equal(result['particle_id'][0], [8, *range(1000, 1007)])
    np.testing.assert_array_equal(result['mass'], 0.125)
    np.testing.assert_array_equal(result['smoothing_length'], 0.5)
    offsets = result['pos'][0] - state['pos'][0, 0]
    np.testing.assert_array_equal(np.abs(offsets), 0.25)
    assert len(np.unique(offsets, axis=0)) == 8
    for name in ('vel', 'temperature', 'material_id', 'material_params'):
        np.testing.assert_array_equal(result[name][0], np.broadcast_to(state[name][0, 0], result[name][0].shape))


def test_unequal_merge(dtype):
    state = scene(dtype, [17, 2, 30], 4)
    state['mass'][0, 0] = 3
    state['smoothing_length'][0, 0] = 2
    state['vel'][0, 0] = [3, 0, -1]
    state['pos'][0, 0] = [-2, 5, 1.5]
    state['temperature'][0, 0] = 280
    state['material_params'][0, 0] = [0.75, 1]
    result = run(state, [(17, 2)], [1])
    np.testing.assert_array_equal(result['particle_id'], [[-1, 2, 30, -1]])
    for name, value in dict(mass=4, pos=[-1, 3, 1.25], vel=[2, 0.5, 0], temperature=286,
                            material_params=[0.625, 2], material_id=3, smoothing_length=np.cbrt(9.)).items():
        check(result[name][0, 1], value, dtype)
        np.testing.assert_array_equal(result[name][0, 2], state[name][0, 2])
    check(result['kinetic_delta'], -13.5, dtype)


def test_duplicate_claims(dtype):
    state = scene(dtype, [5, 4, 3, 2], 4)
    requests = [(3, 5), (4, 3), (3, 2), (2, 3), (3, -1), (2, -1), (5, -1), (5, -1)]
    result = run(state, requests, [4, 4, 1, 4, 4, 4, 1, 4])
    np.testing.assert_array_equal(result['particle_id'], [[5, 4, 1000, 2]])
    np.testing.assert_array_equal(result['mass'], [[0.5, 1, 0.5, 2]])
    np.testing.assert_array_equal(result['next_id'], [1001])


def test_energy_by_request(dtype):
    state = scene(dtype, [3, 6, 1, 8], 4)
    state['vel'][0, 0] = [2, 2, 3]
    state['vel'][0, 3] = [-1, -4, 3]
    state['mass'][0] = [2, 1, 1, 2]
    result = run(state, [(6, 3), (1, 8)], [1, 1])
    np.testing.assert_array_equal(result['particle_id'], [[3, -1, 1, -1]])
    check(result['kinetic_delta'][0], [-3, -12], dtype)
    check(result['vel'][0, [0, 2]], [[1, 2, 3], [-1, -2, 3]], dtype)


def test_invalid_and_masked(dtype):
    state = scene(dtype, [1, 2], 3)
    state['material_id'][0, 1] = 4
    requests = [(2, 1), (1, 1), (777, -1), (2, 777), (-1, -1), (1, -1)]
    run(state, requests, [3, 2, 2, 2, 2, 0], [True] * 5 + [False])
    run(state, requests, [3, 2, 2, 2, 2, 1])


def test_permutation_and_last_slot(dtype):
    state = scene(dtype, [70, 2, 5, 0], 4)
    state['mass'][0] = [4, 3, 1, 2]
    requests = [(70, -1), (5, 2), (0, -1), (70, 5)]
    first = run(state, requests, [5, 1, 1, 4])
    permuted = {name: values[:, [2, 0, 3, 1]] if values.ndim > 1 else values for name, values in state.items()}
    second = run(permuted, requests[::-1], [4, 1, 1, 5])
    first_order = np.argsort(first['particle_id'][0])
    second_order = np.argsort(second['particle_id'][0])
    for name in state.keys() - {'next_id'}:
        np.testing.assert_array_equal(first[name][0, first_order], second[name][0, second_order])


def test_mixed_environments(dtype):
    state = scene(dtype, [9, 11, 12], 3, 129)
    state['mass'][:, 0] = 3
    state['vel'][:, 1, 0] = np.arange(129) / 8
    state['temperature'][:, 0] = np.arange(129) + 250
    state['material_id'][1::3, 0] = 7
    mask = np.ones((129, 2), bool)
    mask[2::3, 0] = False
    expected = np.tile([[1, 1], [3, 5], [0, 5]], (43, 1))
    result = run(state, [(9, 11), (12, -1)], expected, mask)
    np.testing.assert_array_equal(result['next_id'], np.tile([1001, 1000, 1000], 43))
    check(result['vel'][::3, 0, 0], (np.arange(0, 129, 3) / 8 - 3) / 4, dtype)


def test_reference_empty(dtype):
    run(scene(dtype, [], 0), [], [])
    run(scene(dtype, [], 4), [(777, -1)], [2])


@pytest.mark.parametrize('ids', [[4, 4], [-1, 4], [4, 1000]])
def test_bad_identity(dtype, ids):
    with pytest.raises(ValueError, match='unique nonnegative'):
        run(scene(dtype, ids, 3), [(4, -1)], [1])


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, tmp_path, monkeypatch):
    if request.param == 'nki':
        return None
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from tests.support import compiled as compiled_support

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    compiler = compiled_support.namespace()
    root = Path(find_spec('neuronxcc').origin).parent
    driver = root / 'starfish/bin/walrus_driver'
    tables = root / 'pwp/pwp_bin_trainium/act_info.json'
    work = tmp_path / 'sg00'
    built = None

    def compiled(kernel, args):
        nonlocal built
        if built is None:
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
                neff, outputs = compiler['compile_trn2'](kernel.function, *args, artifacts_dir=str(tmp_path),
                                                         simulate_compiled=True)
            log = (tmp_path / 'log-neuron-cc.txt').read_text()
            assert Path(neff).stat().st_size and '--target trn2' in log and 'bir_sim finished' in log
            report = resources(tmp_path)
            assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
            assert report['instructions']['DMA'] == kernel.instructions['DMA'] == 26
            built = kernel
            return outputs
        assert built is kernel
        graph, = work.glob('bir_debug.*after-hbm_usage*.json')
        for name, values in zip(kernel.reads, args, strict=True):
            np.save(work / f'{name}.npy', values)
        paths = [work / f'value_output_{index}-birsim.npy' for index in range(len(kernel.writes))]
        for path in paths:
            path.unlink()
        subprocess.run([driver, '-i', graph, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={tmp_path}',
                        f'--act-root-json={tables}'], cwd=work, check=True, timeout=30,
                       stdout=subprocess.PIPE)
        return tuple(np.load(path) for path in paths)

    return compiled


def _scene(ids, nenv=1, cursor=1000, params=2):
    rng = np.random.default_rng(131)
    particles = np.tile(np.asarray(ids, np.int64), (nenv, 1))
    active = particles >= 0
    state = dict(valid=active, particle_id=particles, material_id=np.where(active, 7, 81),
                 next_id=np.full(nenv, cursor, np.int64))
    for name, width in (('pos', 3), ('vel', 3), ('mass', None), ('temperature', None),
                        ('smoothing_length', None), ('material_params', params)):
        shape = (*active.shape, width) if width is not None else active.shape
        minimum = 0.125 if name in ('mass', 'smoothing_length') else -3.
        values = rng.uniform(minimum, 4., shape).astype(np.float32)
        values[~active] = np.nan
        state[name] = values
    return state


def _check(result, expected, state):
    assert result.keys() == expected.keys()
    np.testing.assert_array_equal(result['status'], expected['status'], err_msg='status')
    unchanged = ~expected['neighbors_dirty']
    for name, reference in expected.items():
        actual = result[name]
        assert actual.shape == reference.shape and actual.dtype == reference.dtype
        if reference.dtype != np.float32:
            np.testing.assert_array_equal(actual, reference, err_msg=name)
            continue
        assert np.isfinite(actual).all()
        np.testing.assert_array_equal(actual[unchanged], reference[unchanged])
        zero = ~expected['valid'] if name in state else reference == 0
        np.testing.assert_array_equal(actual[zero], 0.)
        values = reference.astype(np.float64)
        ratio = np.abs(actual - values) / (16 * np.finfo(np.float32).eps * (np.abs(values) + 1))
        if ratio.size:
            assert ratio.max() <= 1, name
    for env, valid in enumerate(result['valid']):
        live = result['particle_id'][env, valid]
        assert len(live) == len(np.unique(live))
        assert np.all((live >= 0) & (live < result['next_id'][env]))


def _frame(launch, state, pairs, status=None, mask=None, split_count=2, kernel=None):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sph.core.sph_split_merge import kernel as device

    nenv, count = state['valid'].shape
    pairs = np.asarray(pairs, np.int64)
    if pairs.ndim != 3:
        pairs = np.broadcast_to(pairs.reshape(-1, 2), (nenv, pairs.size // 2, 2))
    enabled = np.broadcast_to(True if mask is None else mask, pairs.shape[:2])
    inputs = dict(**state, request=pairs, request_valid=enabled)
    snapshot = {name: values.copy() for name, values in inputs.items()}
    expected = sph_split_merge(**inputs, split_count=split_count)
    if status is not None:
        np.testing.assert_array_equal(expected['status'], np.broadcast_to(status, enabled.shape))
    if kernel is None:
        kernel = device.build(count=max(count, 1), requests=max(1, pairs.shape[1]), split_count=split_count,
                              params=max(1, state['material_params'].shape[2]))
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    result = device.run(**inputs, split_count=split_count, kernel=kernel, launch=launch)
    for name in inputs:
        np.testing.assert_array_equal(inputs[name], snapshot[name])
    _check(result, expected, state)
    return {name: result[name] for name in state}


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 129])
def test_history_reuse(launch, nenv):
    from neuron_sim.sph.core.sph_split_merge import kernel as device

    kernel = device.build(count=4, requests=3)
    state = _scene([17, -1, 2, 8], nenv)
    state['next_id'] += np.arange(nenv)
    fresh = state['next_id'].copy()
    children = _frame(launch, state, [(17, -1), (17, -1), (9999, -1)], [1, 4, 2], kernel=kernel)
    np.testing.assert_array_equal(children['particle_id'][:, 1], fresh)
    full = _frame(launch, children, [(2, -1), (8, -1), (2, -1)], [5, 5, 5], kernel=kernel)
    pairs = np.tile([[0, 17], [2, 2], [2, 8]], (nenv, 1, 1))
    pairs[:, 0, 0] = fresh
    merged = _frame(launch, full, pairs, [1, 2, 0], [True, True, False], kernel=kernel)
    pairs[:, 0, 1] = -1
    pairs[:, 1:] = [[8, -1], [17, -1]]
    recovered = _frame(launch, merged, pairs, [2, 1, 5], kernel=kernel)
    np.testing.assert_array_equal(recovered['particle_id'][:, 1], fresh + 1)
    replay = _frame(launch, state, [(2, -1), (17, 8), (8, -1)], [1, 1, 4], kernel=kernel)
    np.testing.assert_array_equal(replay['next_id'], fresh + 1)
    restored = _frame(launch, state, [(17, -1), (17, -1), (9999, -1)], [1, 4, 2], kernel=kernel)
    for name in state:
        np.testing.assert_array_equal(restored[name], children[name])


@pytest.mark.simulator
def test_pair_priority_and_released_slots(launch):
    state = _scene([5, 4, 3, 2, 10, 12, 6], 7, params=4)
    pairs = [(3, 5), (4, 3), (3, 2), (2, 3), (3, -1), (12, 10), (6, -1), (5, -1), (5, -1)]
    result = _frame(launch, state, pairs, [4, 4, 1, 4, 4, 1, 1, 1, 4])
    np.testing.assert_array_equal(result['particle_id'][0], [5, 4, 1000, 2, 10, 1001, 6])


@pytest.mark.simulator
def test_mixed_tail(launch):
    state = _scene([9, 11, 12], 129)
    state['material_id'][1::3, 0] = 99
    enabled = np.ones((129, 3), bool)
    enabled[2::3, 0] = False
    pairs = np.tile([[9, 11], [12, -1], [11, 9]], (129, 1, 1))
    pairs[2::3, 2, 1] = 11
    pairs[-1] = [[12, 11], [11, 12], [9, -1]]
    expected = np.tile([[1, 1, 4], [3, 5, 3], [0, 5, 2]], (43, 1))
    expected[-1] = [0, 1, 1]
    _frame(launch, state, pairs, expected, enabled)


@pytest.mark.simulator
def test_invalid_material_and_inactive(launch):
    state = _scene([1, 2, -1], 7)
    state['material_id'][:, 1] = 4
    state['particle_id'][:, 2] = 777
    pairs = [(2, 1), (1, 1), (777, -1), (2, 777), (-1, -1), (1, -1)]
    mask = np.ones((7, 6), bool)
    mask[:3, -1] = False
    mask[0] = False
    expected = np.tile([3, 2, 2, 2, 2, 1], (7, 1))
    expected[:3, -1] = 0
    expected[0] = 0
    _frame(launch, state, pairs, expected, mask)


@pytest.mark.simulator
def test_kernel_octants_atomic(launch):
    state = _scene([-1, -1, 8, -1, 19, -1, -1, -1], 7, cursor=(1 << 42) - 3)
    state['valid'][::2, 4] = False
    expected = np.tile([5, 5], (7, 1))
    expected[::2] = [1, 4]
    result = _frame(launch, state, [(8, -1), (8, -1)], expected, split_count=8)
    np.testing.assert_array_equal(result['valid'][1::2], state['valid'][1::2])
    assert len(np.unique(result['pos'][0], axis=0)) == 8


@pytest.mark.simulator
def test_wide_identities(launch):
    base = 1 << 61
    state = _scene([base + 1, base, 0, -1, base + 2], cursor=base + (1 << 21) - 1)
    state['material_id'] += base
    state['material_id'][0, 2] += 1
    pairs = [(base + 2, base), (base, base + 1), (0, base), (base + 2, -1), (0, -1), (base, -1)]
    _frame(launch, state, pairs, [4, 1, 3, 1, 1, 4])


@pytest.mark.simulator
def test_kernel_empty(launch):
    _frame(launch, _scene([], params=0), [], [])


@pytest.mark.simulator
def test_nki_array_entry():
    from neuron_sim.sph.core.sph_split_merge import kernel as device
    from tests.support import kernel_contract_checks as _testing

    state = _scene([17, 2, 30, -1])
    state['mass'][0, :2] = [3, 1]
    state['smoothing_length'][0, :2] = [2, 1]
    state['vel'][0, :2] = [[3, 0, -1], [-1, 2, 3]]
    inputs = dict(**state, request=np.array([[[17, 2]]]), request_valid=np.array([[True]]))
    with _testing.simulator_only():
        result = device.run(**inputs)
    _check(result, sph_split_merge(**inputs), state)
    np.testing.assert_array_equal(result['kinetic_delta'], [[-13.5]])
    np.testing.assert_array_equal(result['vel'][0, 1], [2, 0.5, 0])


@pytest.mark.simulator
def test_nki_detects_duplicate_claim(monkeypatch):
    from neuron_sim.sph.core.sph_split_merge import kernel as device

    original = device._claims

    def forget(cx, inputs, state, pending, keys, claimed, status, split_count):
        cx.issue('fill', claimed, claimed, 0.)
        return original(cx, inputs, state, pending, keys, claimed, status, split_count)

    monkeypatch.setattr(device, '_claims', forget)
    with pytest.raises(AssertionError, match='status'):
        _frame(None, _scene([8, -1, -1]), [(8, -1), (8, -1)], [1, 4])
