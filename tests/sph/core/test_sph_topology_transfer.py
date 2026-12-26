"""Independent all-pairs checks for versioned SPH topology changes, then the kernel against the reference.

The kernel cases run identical versioned SPH scenes on NKI and on compiled trn2 instructions.
"""

from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.sph.core.sph_topology_transfer.reference import sph_topology_transfer
from neuron_sim.sph.core.sph_topology_transfer.reference import sph_topology_transfer as numpy_ref


def _reference_scene(size=4, batch=1, dtype=np.float64):
    shape = batch, size
    pos = np.zeros((*shape, 3), dtype)
    pos[:, :4, 0] = [-0.25, 0.125, 1.5, 0.5]
    pos[:, 3, 1:] = [0.125, -0.25]
    vel = np.zeros_like(pos)
    vel[:, :4] = [[2, -1, 4], [-1, 2, 1], [4, 0, -1], [1, -2, 3]]
    ids = np.full(shape, -1)
    ids[:, :4] = [40, 10, 30, 20]
    mass = np.zeros(shape, dtype)
    mass[:, :4] = [1, 2, 4, 3]
    params = np.zeros((*shape, 2), dtype)
    params[:, :4] = [[1, 2], [1, 2], [2, 3], [1, 4]]
    return dict(pos=pos, vel=vel, mass=mass, temperature=mass.copy(), smoothing_length=(ids >= 0).astype(dtype),
                material_id=np.where(ids >= 0, 0, -1), material_params=params, particle_id=ids, valid=ids >= 0,
                next_id=np.full(batch, 51), generation=ids // 10, support=1., skin=0.25)


def _reference_run(data, requests=(), **options):
    batch = len(data['pos'])
    request = np.asarray(requests, int).reshape(-1, 2)
    request = np.broadcast_to(request, (batch, *request.shape))
    options.setdefault('request_valid', np.ones(request.shape[:2], bool))
    options.setdefault('request_generation', request // 10)
    return sph_topology_transfer(**data, request=request, **options)


def _reference_check(data, result):
    dtype = data['pos'].dtype
    ratios = []

    def close(actual, reference, terms=None):
        assert actual.dtype == dtype
        scale = np.abs(reference) if terms is None else terms
        ratio = np.abs(actual.astype(float) - reference) / (16 * np.finfo(dtype).eps * (1 + scale))
        ratios.append(np.max(ratio, initial=0))
        assert ratios[-1] <= 1, (actual, reference, ratios[-1])

    valid = result['valid']
    mass = result['mass'].astype(float)
    pos = result['pos'].astype(float)
    momentum = mass[..., None] * result['vel']
    before = data['mass'].astype(float)[..., None] * data['vel']
    close(mass.sum(1).astype(dtype), data['mass'].sum(1, dtype=float))
    close(momentum.sum(1).astype(dtype), before.sum(1), np.abs(before).sum(1))
    equal(result['pair_force'][~result['pair_valid']], 0)
    equal(result['candidate_valid'], result['pair'][..., 0] >= 0)
    equal(result['pair_id'][~result['candidate_valid']], -1)
    equal(result['pair_generation'][~result['candidate_valid']], -1)
    equal(result['cache'].neighbors.particle_id, result['particle_id'])
    equal(result['cache'].generation, result['generation'])
    thresholds = np.zeros(2, int)
    comparisons = 0
    for env, radius in enumerate(np.broadcast_to(data['support'], len(valid)).astype(float)):
        active = np.flatnonzero(valid[env])
        density = np.zeros(valid.shape[1])
        edges = []
        candidates = []
        cutoff = radius + np.broadcast_to(data['skin'], len(valid))[env]
        build = result['cache'].neighbors.pos[env].astype(float)
        for left in active:
            for right in active:
                distance2 = sum((pos[env, left] - pos[env, right]) ** 2)
                if left < right:
                    build2 = sum((build[left] - build[right]) ** 2)
                    if build2 < cutoff**2:
                        candidates.append((left, right))
                    comparisons += 1
                    for kind, (value, limit) in enumerate(((distance2, radius**2), (build2, cutoff**2))):
                        thresholds[kind] += int(abs(value - limit) < 16 * np.finfo(dtype).eps * (limit + 1))
                if distance2 < radius**2:
                    density[left] += mass[env, right] * 315 * (radius**2 - distance2)**3 / (64 * np.pi * radius**9)
                    if left < right:
                        edges.append((left, right))
        params = result['material_params'][env].astype(float)
        pressure = (density - params[:, 0]) * params[:, 1]
        close(result['density'][env], density)
        close(result['pressure'][env], pressure)
        mask = result['pair_valid'][env]
        slots = result['candidate_valid'][env]
        pairs = result['pair'][env, slots]
        equal(pairs, np.asarray(candidates, int).reshape(-1, 2))
        equal(result['pair'][env, mask], np.asarray(edges, int).reshape(-1, 2))
        equal(result['pair_id'][env, slots], result['particle_id'][env, pairs])
        equal(result['pair_generation'][env, slots], result['generation'][env, pairs])
        forces = np.zeros((len(edges), 2, 3))
        total = np.zeros_like(pos[env])
        terms = np.zeros_like(total)
        count = np.zeros(len(total), int)
        for edge, (first, second) in enumerate(edges):
            for end, (left, right) in enumerate(((first, second), (second, first))):
                diff = pos[env, left] - pos[env, right]
                slope = -945 * (radius**2 - diff @ diff)**2 / (32 * np.pi * radius**9)
                factor = pressure[left] / density[left]**2 + pressure[right] / density[right]**2
                force = -mass[env, left] * mass[env, right] * factor * slope * diff
                forces[edge, end] = force
                total[left] += force
                terms[left] += abs(force)
                count[left] += 1
        close(result['pair_force'][env, mask], forces)
        close(result['force'][env], total, terms)
        equal(result['count'][env], count)
    if dtype == np.float32:
        assert np.all(100 * thresholds <= comparisons)


def test_same_slot_reuse():
    data = _reference_scene()
    old = _reference_run(data)
    result = _reference_run(data, [(30, -1), (40, 10)], cache=old['cache'])
    equal(result['status'], [[1, 1]])
    equal(result['particle_id'], [[51, 10, 30, 20]])
    equal(result['generation'], [[4, 5, 4, 2]])
    equal(result['mass'], [[2, 3, 2, 3]])
    equal(result['pos'][0, :, 0], [1.75, 0, 1.25, 0.5])
    equal(result['vel'][0, :3], [[4, 0, -1], [0, 1, 2], [4, 0, -1]])
    equal(result['next_id'], [52])
    equal(result['rebuild'], [True])
    assert 40 not in result['pair_id'] and 40 in old['cache'].neighbors.particle_id
    equal(data['particle_id'], [[40, 10, 30, 20]])
    _reference_check(data, result)


def test_merge_and_retire():
    data = _reference_scene()
    result = _reference_run(data, [(20, 10)])
    equal(result['valid'], [[True, True, True, False]])
    equal(result['generation'], [[4, 3, 3, -1]])
    equal(result['mass'], [[1, 5, 4, 0]])
    equal(result['pos'][0, 1], [0.35, 0.075, -0.15])
    equal(result['material_params'][0, 1], [1, 3.2])
    assert 20 not in result['pair_id']
    _reference_check(data, result)


@pytest.mark.parametrize('count', [2, 8])
def test_split_exact_capacity(count):
    data = _reference_scene(3 + count)
    result = _reference_run(data, [(20, -1)], split_count=count)
    equal(result['valid'], True)
    equal(result['generation'][0, 3:], 3)
    equal(result['particle_id'][0, 4:], np.arange(51, 50 + count))
    equal(result['mass'][0, 3:], 3 / count)
    equal(result['pos'][0, 3:].mean(0), data['pos'][0, 3])
    equal(result['next_id'], [50 + count])
    _reference_check(data, result)


@pytest.mark.parametrize(('requests', 'status'), [
    ([(30, -1)], [5]), ([(10, 10), (99, 40), (-5, -1)], [2, 2, 2]),
    ([(10, 20)], [3]), ([(51, -1), (20, -2)], [2, 2]),
])
def test_rejected_preserves_state(requests, status):
    data = _reference_scene()
    data['material_id'][0, 3] = 1
    old = _reference_run(data)
    result = _reference_run(data, requests, cache=old['cache'])
    equal(result['status'], [status])
    equal(result['overflow'], [5 in status])
    equal(result['rebuild'], False)
    equal(result['neighbors_dirty'], False)
    for name in data.keys() - {'skin', 'support'}:
        equal(result[name], data[name])
    _reference_check(data, result)


def test_competing_requests():
    data = _reference_scene()
    result = _reference_run(data, [(40, -1), (30, 10), (20, 10), (10, 20), (30, -1), (10, -1), (51, -1)])
    equal(result['status'], [[5, 4, 1, 4, 1, 4, 2]])
    equal(result['particle_id'], [[40, 10, 30, 51]])
    equal(result['generation'], [[4, 3, 4, 4]])
    equal(result['next_id'], [52])
    equal(result['overflow'], True)
    _reference_check(data, result)


def test_split_order_and_partial_capacity():
    data = _reference_scene(6)
    result = _reference_run(data, [(40, -1), (30, -1), (10, -1), (10, -1)])
    equal(result['status'], [[5, 1, 1, 4]])
    equal(result['particle_id'], [[40, 10, 30, 20, 51, 52]])
    equal(result['generation'], [[4, 2, 4, 2, 2, 4]])
    equal(result['mass'], [[1, 1, 2, 3, 1, 2]])
    equal(result['pos'][0, :, 0], [-0.25, -0.125, 1.25, 0.5, 0.375, 1.75])
    equal(result['next_id'], [53])
    _reference_check(data, result)


def test_exhausted_generation_does_not_wrap():
    data = _reference_scene(5)
    maximum = np.iinfo(np.int64).max
    data['generation'][0, 1] = maximum
    with pytest.raises(ValueError, match='generation exhausted'):
        _reference_run(data, [(10, -1)], request_generation=[[[maximum, -1]]])
    equal(data['next_id'], [51])
    equal(data['mass'], [[1, 2, 4, 3, 0]])


def test_stale_versions_across_frames():
    data = _reference_scene(5)
    first = _reference_run(data, [(30, -1)])
    data.update({key: first[key] for key in data if key in first})
    result = _reference_run(data, [(10, 30), (30, -1), (51, 30)], cache=first['cache'],
                            request_generation=[[[1, 3], [3, -1], [4, 4]]])
    equal(result['status'], [[2, 2, 1]])
    equal(result['generation'], [[4, 1, 5, 2, -1]])
    equal(result['next_id'], [52])
    equal(result['mass'], [[1, 2, 4, 3, 0]])
    _reference_check(data, result)


def test_generation_only_invalidates_one_row():
    data = _reference_scene(batch=2)
    old = _reference_run(data)
    data['generation'][1, 2] += 1
    result = _reference_run(data, cache=old['cache'])
    equal(result['rebuild'], [False, True])
    equal(old['cache'].generation[:, 2], 3)
    _reference_check(data, result)


def test_cross_cell_and_buffer_reuse():
    data = _reference_scene()
    data['pos'][0, 2] = [1.5, 0.125, -0.25]
    old = _reference_run(data)
    _reference_check(data, old)
    data['pos'][0, 2, 0] -= 0.125
    near = _reference_run(data, cache=old['cache'])
    equal(near['rebuild'], False)
    assert near['pair_valid'].sum() == old['pair_valid'].sum() + 1
    _reference_check(data, near)
    data['pos'][0, 2, 0] = -0.25
    moved = _reference_run(data, cache=near['cache'])
    equal(moved['rebuild'], True)
    _reference_check(data, moved)


def test_empty_and_coincident():
    data = _reference_scene(batch=2)
    data['valid'][0] = False
    data['mass'][0] = 0
    data['pos'][1] = 0
    result = _reference_run(data)
    equal(result['force'], 0)
    equal(result['pair_valid'].sum(1), [0, 6])
    _reference_check(data, result)


def test_float32_129_environments():
    data = _reference_scene(size=12, batch=129, dtype=np.float32)
    rows = np.arange(129)
    corners = np.indices((2, 2, 2)).reshape(3, -1).T
    data['pos'][:, 4:] = [0.25, 0.5, 0.25] + (0.375 + (rows % 5)[:, None, None] / 16) * corners
    data['particle_id'][:, 4:] = np.arange(41, 49)
    data['generation'][:, 4:] = 4
    data['material_id'][:, 4:] = 1
    data['material_params'][:, 4:] = [2, 1]
    data['smoothing_length'][:, 4:] = 0.5
    data['valid'][:, 4:] = True
    data['mass'][:, 4:] = np.arange(1, 9) / 4
    data['pos'][:, :, 0] += (rows[:, None] - 64) / 8
    data['mass'] *= (1 + rows[:, None] % 7)
    data['support'] = np.where(rows % 2, 1., 1.125).astype(np.float32)
    old = _reference_run(data)
    data['pos'][:, 4:, 2] += (rows[:, None] % 3 - 1) / 16
    enabled = np.column_stack((rows % 3 != 0, rows % 3 == 1))
    result = _reference_run(data, [(10, 40), (30, -1)], request_valid=enabled, cache=old['cache'])
    equal(result['status'], enabled.astype(int))
    equal(result['rebuild'], enabled[:, 0])
    equal(result['next_id'], 51 + enabled[:, 1])
    equal(result['particle_id'][:, 0], np.choose(rows % 3, [40, 51, -1]))
    equal(result['generation'][:, 0], np.choose(rows % 3, [4, 4, -1]))
    equal(result['generation'][:, 1], np.where(enabled[:, 0], 5, 1))
    equal(result['mass'][:, 0], np.choose(rows % 3, [1, 2, 0]) * (1 + rows % 7))
    equal(result['mass'][:, 1], np.where(enabled[:, 0], 3, 2) * (1 + rows % 7))
    equal(result['mass'][:, 2], np.where(enabled[:, 1], 2, 4) * (1 + rows % 7))
    equal(result['pos'][:, 1, 0], (rows - 64) / 8 + np.where(enabled[:, 0], 0, 0.125))
    equal(result['pos'][:, 2, 0], (rows - 64) / 8 + np.where(enabled[:, 1], 1.25, 1.5))
    equal(result['vel'][enabled[:, 0], 1], np.tile([0, 1, 2], (enabled[:, 0].sum(), 1)))
    equal(result['vel'][enabled[:, 1], 0], data['vel'][enabled[:, 1], 2])
    equal(result['valid'][:, 0], rows % 3 != 2)
    equal(result['pos'][:, 3:], data['pos'][:, 3:])
    equal(result['mass'][:, 3:], data['mass'][:, 3:])
    _reference_check(data, result)


@pytest.fixture(params=('nki', 'trn2'))
def launch(request, tmp_path):
    from tests.support import compiled
    from tests.support.kernel_contract_checks import simulator_only

    compiler = compiled.namespace()
    launches = []

    def run(leaf, *inputs):
        assert leaf.sbuf_peak <= 212984
        if request.param == 'nki':
            with simulator_only():
                return leaf.simulate_batch(*inputs)
        folder = tmp_path / str(len(launches))
        launches.append(folder)
        folder.mkdir()
        neff, outputs = compiler['compile_trn2'](leaf.function, *inputs, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        log = (folder / 'log-neuron-cc.txt').read_text()
        assert '--target trn2' in log and 'bir_sim finished' in log
        return outputs

    return run


def _kernel_scene(nenv=1):
    def batch(values, dtype=np.float32):
        return np.repeat(np.asarray(values, dtype)[None], nenv, axis=0)

    return dict(pos=batch([[-.3, .1, .05], [.15, 0, -.1], [.72, .2, -.05]]),
                vel=batch([[1, -2, 3], [-1, 2, 1], [2, 1, -1]]), mass=batch([1, 2, 3]),
                temperature=batch([12, 18, 25]), smoothing_length=batch([.8, .6, .4]),
                material_id=batch([2, 2, 2], int), material_params=batch([[1, 2], [1, 3], [2, 4]]),
                particle_id=batch([40, 10, 30], int), generation=batch([4, 1, 3], int),
                valid=batch([True, True, True], bool), next_id=batch(51, int),
                request=batch([[30, -1], [40, 10]], int), request_valid=batch([True, True], bool),
                request_generation=batch([[3, -1], [4, 1]], int), support=1., skin=.25)


def _kernel_check(actual, expected):
    assert actual.keys() == expected.keys()
    worst = 0.
    absolute = np.zeros_like(expected['force'], dtype=float)
    for env, index in zip(*np.nonzero(expected['pair_valid']), strict=True):
        absolute[env, expected['pair'][env, index]] += np.abs(expected['pair_force'][env, index])

    def compare(name, observed, target):
        nonlocal worst
        assert observed.dtype == target.dtype and observed.shape == target.shape, name
        if target.dtype != np.float32:
            np.testing.assert_array_equal(observed, target, err_msg=name)
            return
        finite = np.isfinite(target)
        np.testing.assert_array_equal(np.isfinite(observed), finite)
        np.testing.assert_array_equal(observed[~finite], target[~finite])
        scale = absolute if name == 'force' else np.abs(target.astype(float))
        ratio = np.abs(observed[finite].astype(float) - target[finite]) / (16 * np.finfo(np.float32).eps *
                                                                         (1 + scale[finite]))
        maximum = ratio.max(initial=0.)
        worst = max(worst, maximum)
        assert maximum <= 1, (name, maximum, observed, target)

    for name, value in expected.items():
        if name != 'cache':
            compare(name, actual[name], value)
    compare('cache.generation', actual['cache'].generation, expected['cache'].generation)
    for name, target in expected['cache'].neighbors._asdict().items():
        compare('cache.' + name, getattr(actual['cache'].neighbors, name), target)
    np.testing.assert_array_equal(actual['pair_force'][~expected['pair_valid']], 0)
    np.testing.assert_array_equal(actual['pair_force'][:, :, 0], -actual['pair_force'][:, :, 1])


def _kernel_run(data, launch):
    from neuron_sim.sph.core.sph_topology_transfer import kernel

    expected = numpy_ref(**data)
    left, right = np.triu_indices(expected['valid'].shape[1], 1)
    valid = expected['valid'][:, left] & expected['valid'][:, right]
    table = expected['cache'].neighbors
    for pos, radius in ((expected['pos'], table.smoothing_length), (table.pos, table.smoothing_length + table.skin)):
        distance = np.sum((pos[:, left] - pos[:, right]) ** 2, axis=2)
        limit = radius[:, None] ** 2
        near = valid & (np.abs(distance - limit) < 16 * np.finfo(np.float32).eps * (limit + 1))
        assert near.sum() <= .01 * valid.sum()
    actual = kernel.sph_topology_transfer(**data, launch=launch)
    _kernel_check(actual, expected)
    return actual


@pytest.mark.simulator
@pytest.mark.compiled
def test_release_and_reuse(launch):
    data = _kernel_scene()
    old = _kernel_run(dict(data, request_valid=np.zeros_like(data['request_valid'])), launch)
    data['cache'] = old['cache']
    actual = _kernel_run(data, launch)
    np.testing.assert_array_equal(actual['particle_id'], [[51, 10, 30]])
    np.testing.assert_array_equal(actual['generation'], [[4, 5, 4]])
    assert np.any(actual['pair_force'])
    assert actual['rebuild'].all()
    assert not np.array_equal(actual['pair_id'], old['pair_id'])


@pytest.mark.simulator
@pytest.mark.compiled
def test_split_then_merge(launch):
    from neuron_sim.sph.core.sph_topology_transfer import kernel

    data = _kernel_scene(3)
    data['valid'][:, 0] = False
    data['request_valid'][:, 1] = False
    first = _kernel_run(data, launch)
    data.update({name: first[name] for name in (*kernel._STATE, 'cache')})
    data['request'][:, 0] = [51, 30]
    data['request_generation'][:, 0] = [4, 4]
    second = _kernel_run(data, launch)
    assert second['rebuild'].all() and not second['valid'][:, 0].any()
    np.testing.assert_array_equal(second['generation'][:, 2], 5)


@pytest.mark.simulator
@pytest.mark.compiled
def test_full_and_competing(launch):
    data = _kernel_scene(4)
    data['request_valid'][0, 1] = False
    data['request'][1:, 0] = [30, 10]
    data['request_generation'][1:, 0] = [3, 1]
    data['request'][2, 0] = [10, 40]
    data['request_generation'][2, 0] = [1, 4]
    data['request'][3, 0] = [10, -1]
    data['request_generation'][3, 0] = [1, 999]
    result = _kernel_run(data, launch)
    np.testing.assert_array_equal(result['status'], [[5, 0], [1, 4], [1, 4], [4, 1]])


@pytest.mark.simulator
@pytest.mark.compiled
def test_invalid_stale_material(launch):
    data = _kernel_scene(3)
    data['request_generation'][0, 0, 0] = 2
    data['material_id'][0, 1] = 3
    data['request'][1] = [[-5, -1], [10, 10]]
    data['request_generation'][1, 1] = [1, 1]
    data['request'][2, 0] = [51, -1]
    data['request_generation'][2, 1, 1] = -1
    result = _kernel_run(data, launch)
    np.testing.assert_array_equal(result['status'], [[2, 3], [2, 2], [2, 2]])


@pytest.mark.simulator
@pytest.mark.compiled
def test_cross_cell_and_cache(launch):
    data = _kernel_scene(5)
    data['request_valid'][:] = False
    data['pos'][:, 2, 0] = 1.32
    old = _kernel_run(data, launch)
    data['cache'] = old['cache']
    data['pos'][0, 2, 0] += .1
    data['pos'][1, 2, 0] = .4
    data['generation'][2, 1] += 1
    data['particle_id'][3, 2] = 31
    data['support'] = np.array([1, 1, 1, 1, .7], np.float32)
    result = _kernel_run(data, launch)
    np.testing.assert_array_equal(result['rebuild'], [False, True, True, True, True])
    np.testing.assert_array_equal(result['pair'][0], old['pair'][0])
    assert not np.array_equal(result['pair'][1], old['pair'][1])
    with pytest.raises(AssertionError, match='pair'):
        _kernel_check(dict(result, pair=old['pair']), numpy_ref(**data))


@pytest.mark.simulator
@pytest.mark.compiled
def test_tail_and_large_id(launch):
    data = _kernel_scene(129)
    env = np.arange(129)
    data['pos'][:, 1, 2] += env / 1024
    data['mass'][:, 2] += env / 128
    data['request_valid'][::3, 1] = False
    data['request_valid'][1::3, 0] = False
    data['next_id'] += 2**25
    data['generation'][:, 2] += 2**25
    data['request_generation'][:, 0, 0] += 2**25
    result = _kernel_run(data, launch)
    assert result['particle_id'][-1, 0] == 2**25 + 51
    assert result['overflow'][0] and not result['overflow'][-1]
