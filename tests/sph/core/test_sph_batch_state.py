"""Restore and advance checks for the SPH batch layout, then the kernel against the reference.

The kernel cases replay independent reference and device state chains with one build per backend.
"""

import subprocess
from importlib.util import find_spec
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.runtime.layout import extensions, field_shapes
from neuron_sim.sph.core.sph_batch_state import reference as batch
from neuron_sim.sph.core.sph_batch_state import reference as numpy_ref
from neuron_sim.sph.core.sph_fluid_step.reference import sph_fluid_step
from neuron_sim.sph.core.sph_topology_transfer.reference import sph_topology_transfer
from tests.support.chip_probe import resources

REAL = pytest.mark.parametrize('dtype', [np.float32, np.float64])
BATCH = pytest.mark.parametrize('nenv', [1, 7, 129])
MATERIAL = ('mass', 'temperature', 'material_id', 'material_params', 'smoothing_length')
PARTICLES = ('pos', 'vel', 'valid', 'particle_id', 'generation', *MATERIAL)
FIELDS = (*PARTICLES, 'next_id', 'cache_pos', 'cache_particle_id', 'cache_generation', 'cache_pair',
          'cache_valid', 'cache_smoothing_length', 'cache_skin', 'density', 'pressure', 'force', 'pair_valid')


def _reference_scene(plan):
    data = plan.empty()
    env, slot = np.indices(data.valid.shape)
    data.valid[:] = True
    data.particle_id[:] = [32, 7, 18, 54, 91]
    data.generation[:] = [1, 0, 2, 3, 4]
    data.next_id[:] = 100
    data.pos[..., 0] = [-0.4, 0.12, 0.7, 2.3, 3.4]
    data.pos[..., 1] = env / 16
    data.vel[..., 0] = (slot - 2) / 8
    data.vel[..., 2] = env / 100
    data.mass[:] = 1 + slot / 4
    data.temperature[:] = 270 + env + slot
    data.smoothing_length[:] = 0.2 + slot / 16
    data.material_id[:] = [1, 1, 2, 2, 3]
    data.material_params[..., 0] = 2 + slot / 8
    data.material_params[..., 1] = 0.5 + slot / 8
    data.material_params[..., 2] = env + 10 * slot
    return data


def _reference(initial, history, rows):
    expected = {name: getattr(initial, name)[rows].copy() for name in (*PARTICLES, 'next_id')}
    for local, env in enumerate(rows):
        for dest, active in enumerate(initial.valid[env]):
            if not active:
                for name in PARTICLES:
                    expected[name][local, dest] = -1 if name in ('particle_id', 'material_id', 'generation') else 0
                continue
            matches = np.flatnonzero(history.valid[env] & (history.particle_id[env] == initial.particle_id[env, dest])
                                     & (history.generation[env] == initial.generation[env, dest]))
            if matches.size:
                assert matches.size == 1
                for name in MATERIAL:
                    expected[name][local, dest] = getattr(history, name)[env, matches[0]]
    return expected


def _same(actual, expected, mask):
    for name in FIELDS:
        left, right = getattr(actual, name), getattr(expected, name)
        assert left[mask].tobytes() == right[mask].tobytes(), name
        assert not np.shares_memory(left, right)


def _reference_thresholds(pos, valid, limit):
    left, right = np.triu_indices(valid.shape[1], 1)
    delta = pos[:, left] - pos[:, right]
    distances = np.sum(delta * delta, axis=-1)[valid[:, left] & valid[:, right]]
    points = np.count_nonzero(abs(distances - limit) < 16 * np.finfo(np.float32).eps * (limit + 1))
    assert 100 * points <= distances.size


def _two_steps(plan, data, rows, expected, skin=0.25):
    params = expected['material_params']
    for frame in range(2):
        if plan.dtype == np.float32:
            _reference_thresholds(expected['pos'], expected['valid'], 1)
            _reference_thresholds(data.cache_pos[rows], expected['valid'], (1 + skin)**2)
        fresh = sph_fluid_step(expected['pos'], expected['vel'], expected['mass'], expected['valid'],
                               np.zeros(3), 1, 1, plan.npair, params[..., 0], params[..., 1], 0.08, 0, 0.02,
                               eos='linear')
        if frame == 0:
            for name, key in [('density', 'density'), ('pressure', 'pressure'), ('force', 'pressure_force')]:
                np.testing.assert_array_equal(getattr(data, name)[rows], fresh[key], strict=True)
        data, _ = plan.step(data, 1, skin, 0.02, viscosity=0.08, env_ids=rows)
        for name in ('pos', 'vel', 'density', 'pressure', 'force'):
            np.testing.assert_array_equal(getattr(data, name)[rows], fresh[name], strict=True, err_msg=name)
        for local, env in enumerate(rows):
            np.testing.assert_array_equal(data.cache_pair[env, data.pair_valid[env]],
                                          fresh['pair'][local, fresh['pair_valid'][local]])
        expected.update(pos=fresh['pos'], vel=fresh['vel'])
    return data


@REAL
@BATCH
@pytest.mark.parametrize('case', ['reorder', 'replace', 'generation', 'empty', 'unchanged'])
def test_restore_and_advance(dtype, nenv, case):
    plan = batch.BatchLayout(nenv, 5, 3, dtype)
    original = _reference_scene(plan)
    live, rebuilt = plan.reset(plan.empty(), None, original, 1, 0.25)
    assert rebuilt.all()
    rows = np.unique([0, nenv // 2, nenv - 1])[::-1]
    mask = np.isin(np.arange(nenv), rows)
    initial = _reference_scene(plan)
    initial.temperature[:] += 80
    initial.mass[:] += 3
    initial.material_params[:] += 1
    initial.vel[..., 1] = 0.3
    if case == 'reorder':
        for name in ('particle_id', 'generation', 'pos', 'vel'):
            getattr(initial, name)[:] = getattr(original, name)[:, [4, 2, 1, 3, 0]]
    elif case == 'replace':
        initial.particle_id[:, 1] = 100
        initial.next_id[:] = 101
        initial.valid[:, 3] = False
        initial.pos[:, 3] = np.nan
    elif case == 'generation':
        initial.generation[:, 2] += 1
    elif case == 'empty':
        initial.valid[:] = False
    initial.particle_id[~mask] = -1
    live.pos[~mask, 0, 0] += 5
    live.cache_skin[~mask] = 0.75
    expected = _reference(initial, original, rows)
    restored, rebuilt = plan.reset(live, rows, initial, 1, 0.25, history=live)
    np.testing.assert_array_equal(rebuilt, mask & (case != 'unchanged'))
    for name, value in expected.items():
        np.testing.assert_array_equal(getattr(restored, name)[rows], value, strict=True, err_msg=name)
    for name in ('pos', 'generation', 'valid', 'particle_id'):
        np.testing.assert_array_equal(getattr(restored, 'cache_' + name)[rows], expected[name])
    for env in rows:
        candidates = [pair for pair in combinations(np.flatnonzero(restored.valid[env]), 2)
                      if np.linalg.norm(restored.pos[env, pair[0]] - restored.pos[env, pair[1]]) < 1.25]
        np.testing.assert_array_equal(restored.cache_pair[env, :len(candidates)], np.array(candidates).reshape(-1, 2))
        assert (restored.cache_pair[env, len(candidates):] == -1).all()
    _same(restored, live, ~mask)
    final = _two_steps(plan, restored, rows, expected)
    _same(final, live, ~mask)


@REAL
@BATCH
def test_restore_after_merge_and_split(dtype, nenv):
    plan = batch.BatchLayout(nenv, 5, 3, dtype)
    initial = _reference_scene(plan)
    requests = np.tile([[32, 7], [18, -1]], (nenv, 1, 1))
    versions = np.tile([[1, 0], [2, -1]], (nenv, 1, 1))
    changed = sph_topology_transfer(**{name: getattr(initial, name) for name in (*PARTICLES, 'next_id')},
                                    request=requests, request_generation=versions,
                                    request_valid=np.ones((nenv, 2), bool), support=1, skin=0.25)
    assert (changed['status'] == 1).all()
    products = initial.replace(**{name: changed[name] for name in (*PARTICLES, 'next_id')})
    live, _ = plan.reset(plan.empty(), None, products, 1, 0.25)
    assert (live.particle_id[:, 0] == 100).all()
    rows = np.arange(0, nenv, 2)
    restored, rebuilt = plan.reset(live, np.arange(nenv) % 2 == 0, initial, 1, 0.25)
    np.testing.assert_array_equal(rebuilt, np.arange(nenv) % 2 == 0)
    expected = _reference(initial, initial, rows)
    for name, value in expected.items():
        np.testing.assert_array_equal(getattr(restored, name)[rows], value)
    _two_steps(plan, restored, rows, expected)


@REAL
def test_cache_reference_and_crossing(dtype, monkeypatch):
    from neuron_sim.sph.core.sph_neighbor_cache import reference as neighbors

    calls = []
    search = neighbors.sph_cell_neighbors

    def counted(*args):
        calls.append(args[0].copy())
        return search(*args)

    monkeypatch.setattr(neighbors, 'sph_cell_neighbors', counted)
    plan = batch.BatchLayout(7, 5, 3, dtype)
    initial = _reference_scene(plan)
    data, _ = plan.reset(plan.empty(), None, initial, 1, 0.25)
    assert len(calls) == 7
    calls.clear()
    same, rebuilt = plan.reset(data, None, data, 1, 0.25)
    _same(same, data, slice(None))
    assert not rebuilt.any() and not calls
    moved = _reference_scene(plan)
    moved.pos[:, 4, 0] -= 0.11
    first, rebuilt = plan.reset(data, None, moved, 1, 0.25)
    assert not rebuilt.any() and not calls
    np.testing.assert_array_equal(first.cache_pos, initial.pos)
    assert (first.pair_valid.sum(axis=1) == data.pair_valid.sum(axis=1) + 1).all()
    moved.pos[0, 4, 0] -= 0.04
    moved.pos[1, 3, 0] = 1.45
    moved.particle_id[2, 2] = 65
    moved.generation[3, 1] += 1
    support = np.ones(7, dtype)
    skin = np.full(7, 0.25, dtype)
    support[4] = 1.2
    skin[5] = 0.4
    second, rebuilt = plan.reset(first, None, moved, support, skin)
    np.testing.assert_array_equal(rebuilt, [True] * 6 + [False])
    assert len(calls) == 6
    np.testing.assert_array_equal(second.cache_pos[:6], moved.pos[:6])
    np.testing.assert_array_equal(second.cache_pos[6], initial.pos[6])
    rows = np.array([0, 1, 2, 3, 6])
    _two_steps(plan, second, rows, _reference(moved, moved, rows))


@REAL
def test_second_step_new_pair(dtype):
    plan = batch.BatchLayout(1, 5, 3, dtype)
    initial = _reference_scene(plan)
    initial.vel[0, 3, 0] = -40
    data, _ = plan.reset(plan.empty(), None, initial, 1, 0.25)
    rows = np.array([0])
    final = _two_steps(plan, data, rows, _reference(initial, initial, rows))
    assert [2, 3] in final.cache_pair[0, final.pair_valid[0]].tolist()


@REAL
@pytest.mark.parametrize('bad', ['duplicate', 'history', 'generation', 'mass', 'pos', 'cursor', 'params', 'skin'])
def test_transaction(dtype, bad):
    plan = batch.BatchLayout(7, 5, 3, dtype)
    data, _ = plan.reset(plan.empty(), None, _reference_scene(plan), 1, 0.25)
    target = _reference_scene(plan)
    target.vel[:] += 3
    history = _reference_scene(plan)
    skin = np.full(7, 0.25, dtype)
    if bad == 'duplicate':
        target.particle_id[-1, 1] = 32
    elif bad == 'history':
        history.particle_id[-1, 4] = 7
    elif bad == 'generation':
        target.generation[-1, 3] = -1
    elif bad == 'mass':
        history.mass[-1, 4] = 0
    elif bad == 'pos':
        target.pos[-1, 4] = np.nan
    elif bad == 'cursor':
        target.next_id[-1] = 91
    elif bad == 'params':
        history.material_params[-1, 1, 2] = np.inf
    else:
        skin[-1] = -1
    inputs = (data, target, history)
    before = [getattr(item, name).tobytes() for item in inputs for name in FIELDS]
    with pytest.raises(ValueError):
        plan.reset(data, [1, 6], target, 1, skin, history=history)
    assert before == [getattr(item, name).tobytes() for item in inputs for name in FIELDS]


@REAL
def test_layout_and_selection(dtype):
    plan = batch.BatchLayout(7, 5, 3, dtype)
    assert batch not in extensions()
    assert set(batch.BINDING.writes) == set(FIELDS) == {spec.name for spec in batch.FIELDS}
    assert set(batch.BINDING.reads) == set(FIELDS) - {'density', 'pressure', 'force', 'pair_valid'}
    data = _reference_scene(plan)
    for spec in batch.FIELDS:
        assert getattr(data, spec.name).shape == (7, *field_shapes(spec, plan)[0])
    assert data.cache_pair.shape == (7, 10, 2) and data.cache_pair.dtype == np.int32
    assert data.material_params.shape == (7, 5, 3) and data.pos.dtype == dtype
    assert data.generation.dtype == data.particle_id.dtype == np.int64
    for ids in ([1, 1], [1.5], [True], [[1]], [-1], [7], np.array([], bool), np.array([], float)):
        with pytest.raises((ValueError, IndexError)):
            plan.reset(data, ids, data, 1, 0.25)
    same, rebuilt = plan.reset(data, [], None, 1, 0.25)
    _same(same, data, slice(None))
    assert not rebuilt.any()
    cleared, _ = plan.reset(data, [6], None, 1, 0.25)
    assert not cleared.valid[6].any() and cleared.next_id[6] == 0
    assert (cleared.particle_id[6] == -1).all() and not cleared.mass[6].any()
    for nenv, size in [(0, 5), (1, 0)]:
        empty = batch.BatchLayout(nenv, size, 2, dtype)
        result, rebuilt = empty.step(empty.empty(), 1, 0.25, 0.01)
        assert result.pos.shape == (nenv, size, 3) and rebuilt.all()


BOUND = 16 * np.finfo(np.float32).eps


@pytest.fixture(scope='module', params=('nki', pytest.param('trn2', marks=pytest.mark.compiled)))
def backend(request, tmp_path_factory):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sph.core.sph_batch_state import kernel as device
    from tests.support import compiled as compiled_support
    from tests.support import kernel_contract_checks as _testing

    assert device.BINDING == numpy_ref.BINDING
    leaf = device.build(size=4, channels=3)
    folder = tmp_path_factory.mktemp('batch_state')
    work = folder / 'sg00'
    compiled = None

    def launch(kernel, *args):
        nonlocal compiled
        assert kernel is leaf
        if request.param == 'nki':
            with _testing.simulator_only():
                return kernel.simulate_batch(*args)
        if compiled is None:
            compiler = compiled_support.namespace()
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
                neff, outputs = compiler['compile_trn2'](kernel.function, *args, artifacts_dir=str(folder),
                                                         simulate_compiled=True)
            log = (folder / 'log-neuron-cc.txt').read_text()
            assert Path(neff).stat().st_size and '--target trn2' in log and 'bir_sim finished' in log
            report = resources(folder)
            assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
            assert report['instructions']['DMA'] == kernel.instructions['DMA']
            compiled, = work.glob('bir_debug.*after-hbm_usage*.json')
            return outputs
        root = Path(find_spec('neuronxcc').origin).parent
        driver = root / 'starfish/bin/walrus_driver'
        tables = root / 'pwp/pwp_bin_trainium/act_info.json'
        for name, values in zip(kernel.input_names, args, strict=True):
            np.save(work / f'{name}.npy', values)
        paths = [work / f'value_output_{index}-birsim.npy' for index in range(len(kernel.output_names))]
        for path in paths:
            path.unlink()
        subprocess.run([driver, '-i', compiled, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}', f'--act-root-json={tables}'],
                       cwd=work, check=True, timeout=30, stdout=subprocess.PIPE)
        return tuple(np.load(path) for path in paths)

    return leaf, launch


def _kernel_scene(plan):
    data = plan.empty()
    env, slot = np.indices(data.valid.shape)
    data.valid[:] = True
    data.particle_id[:] = [7, 7 + 2**48, 2**40 + 7, 29]
    data.generation[:] = [1, 2, 3, 4]
    data.next_id[:] = 2**55 + np.arange(plan.nenv) + 1
    data.pos[..., 0] = [-.375, .125, .75, 2.25]
    data.pos[..., 1] = env / 32
    data.vel[..., 0] = (slot - 1) / 8
    data.vel[..., 2] = env / 128
    data.mass[:] = 1 + slot / 4
    data.temperature[:] = 270 + env + 4 * slot
    data.smoothing_length[:] = .25 + slot / 16
    data.material_id[:] = 2**53 + 8 * env + slot
    data.material_params[..., 0] = 2 + slot / 8
    data.material_params[..., 1] = .5 + slot / 8
    data.material_params[..., 2] = env + slot * 10
    return data


def _check(result, reference, selected):
    actual, bits = result
    expected, rebuild = reference
    np.testing.assert_array_equal(bits, rebuild, strict=True, err_msg='rebuild')
    worst = (0., '', 0)
    for name in numpy_ref.BINDING.writes:
        got, target = getattr(actual, name), getattr(expected, name)
        assert got.shape == target.shape and got.dtype == target.dtype
        assert got[~selected].tobytes() == target[~selected].tobytes(), name
        if name not in ('pos', 'vel', 'cache_pos', 'density', 'pressure', 'force'):
            np.testing.assert_array_equal(got, target, strict=True, err_msg=name)
            continue
        np.testing.assert_array_equal(got[target == 0], 0., err_msg=name)
        finite = np.isfinite(target)
        np.testing.assert_array_equal(got[~finite], target[~finite])
        values = target.astype(float)
        ratio = np.zeros_like(values)
        ratio[finite] = np.abs(got[finite] - values[finite]) / (BOUND * (1 + np.abs(values[finite])))
        worst = max(worst, (ratio.max(), name, np.unravel_index(ratio.argmax(), ratio.shape)[0]))
        assert ratio.max() <= 1, (name, worst, got, target)


def _kernel_thresholds(source, old, mask, support, skin, totals):
    if source is None:
        return
    left, right = np.triu_indices(source.valid.shape[1], 1)
    valid = source.valid & mask[:, None]
    edges = valid[:, left] & valid[:, right]
    squared = np.sum((source.pos[:, left] - source.pos[:, right])**2, axis=2)
    movement = np.sum((source.pos - old.cache_pos)**2, axis=2)
    radius, padding = (np.asarray(value, np.float32).reshape(-1, 1) for value in (support, skin))
    checks = ((squared, radius**2, edges), (squared, (radius + padding)**2, edges),
              (movement, padding**2 / 4, valid & old.cache_valid))
    for index, (distance, limit, active) in enumerate(checks):
        near = np.count_nonzero(active & (abs(distance - limit) < BOUND * (limit + 1)))
        totals[index] += (near, active.sum())
        assert totals[index, 0] * 100 <= totals[index, 1]


class _Chain:
    def __init__(self, backend, nenv):
        self.leaf, self.launch = backend
        self.plan = numpy_ref.BatchLayout(nenv, 4, 3, np.float32)
        self.actual, self.expected = self.plan.empty(), self.plan.empty()
        self.all = np.ones(nenv, bool)
        self.totals = np.zeros((3, 2), int)

    def frame(self, initial, mask, *, history=None, support=1., skin=.25, advance=False):
        from neuron_sim.sph.core.sph_batch_state import kernel as device

        old = self.expected
        if advance:
            reference = self.plan.step(old, support, skin, .02, viscosity=.08, env_ids=mask)
            initial = self.actual
        else:
            previous = old if history is self.actual else history
            reference = self.plan.reset(old, mask, initial, support, skin, history=previous)
        _kernel_thresholds(old if advance else initial, old, mask, support, skin, self.totals)
        result = device.run(self.leaf, self.actual, initial, mask, support, skin, history=history,
                            dt=.02 if advance else 0., viscosity=.08 if advance else 0., launch=self.launch)
        _check(result, reference, mask)
        for name in numpy_ref.BINDING.writes:
            output, before = getattr(result[0], name), getattr(self.actual, name)
            assert not np.shares_memory(output, before)
            assert output[~mask].tobytes() == before[~mask].tobytes(), name
        self.actual, self.expected = result[0], reference[0]
        return result[1]


@pytest.mark.simulator
@pytest.mark.parametrize('case', ['reorder', 'mixed', 'generation', 'deleted', 'clear', 'tail'])
def test_claim(backend, case):
    chain = _Chain(backend, 129 if case == 'tail' else 7)
    initial = _kernel_scene(chain.plan)
    history = _kernel_scene(chain.plan)
    history.mass[:] += .5
    history.material_params[..., :2] += .125
    history.smoothing_length[:] *= 2
    history.temperature[:] += 100
    history.material_id[:] += 99
    history.particle_id[:] = history.particle_id[:, ::-1].copy()
    history.generation[:] = history.generation[:, ::-1].copy()
    chain.frame(initial, chain.all)
    mask = np.arange(chain.plan.nenv) % 3 != 1
    initial.cache_pos[:] = -90
    initial.cache_pair[:] = 0
    initial.vel[:] += .25
    if case == 'mixed':
        initial.particle_id[::2, 1] = 77
        history.valid[::2, 3] = False
    elif case == 'generation':
        initial.generation[::2, 1] += 2**48
    elif case == 'deleted':
        initial.valid[:, 1] = False
        initial.pos[:, 1] = np.nan
        initial.mass[:, 1] = np.nan
    elif case == 'clear':
        initial = None
    elif case == 'tail':
        initial.particle_id[-1, 0] = 1234
        initial.pos[-1, 3, 0] = 1.5
    bits = chain.frame(initial, mask, history=history)
    if case == 'reorder':
        assert not bits.any()
        assert chain.actual.mass[0, 0] == history.mass[0, 3]
    if case == 'tail':
        assert bits[-1] and not bits[:-1].any()
    if case == 'generation':
        np.testing.assert_array_equal(bits, mask & (np.arange(7) % 2 == 0))


@pytest.mark.simulator
def test_reselect(backend):
    chain = _Chain(backend, 7)
    initial = _kernel_scene(chain.plan)
    first = np.arange(7) % 2 == 0
    chain.frame(initial, first)
    initial.particle_id[:, [0, 1]] = initial.particle_id[:, [1, 0]]
    initial.temperature[:] += 61
    chain.frame(initial, ~first)
    chain.frame(None, np.zeros(7, bool))
    np.testing.assert_array_equal(chain.actual.particle_id[:, 0], np.where(first, 7, 2**48 + 7))


@pytest.mark.simulator
def test_swap_and_continue(backend):
    chain = _Chain(backend, 7)
    initial = _kernel_scene(chain.plan)
    initial.generation[:] = 3
    chain.frame(initial, chain.all)
    initial.particle_id[:, [0, 1]] = initial.particle_id[:, [1, 0]]
    initial.particle_id[::2, 2] = 117
    initial.mass[:] += 1
    initial.next_id[:] += 5
    mask = np.arange(7) != 3
    bits = chain.frame(initial, mask, history=chain.actual)
    np.testing.assert_array_equal(bits, mask)
    np.testing.assert_array_equal(chain.actual.mass[0], [1.25, 1., 2.5, 1.75])
    chain.frame(None, chain.all, advance=True)
    chain.frame(None, chain.all, advance=True)


@pytest.mark.simulator
def test_reuse_then_rebuild(backend):
    chain = _Chain(backend, 7)
    initial = _kernel_scene(chain.plan)
    initial.pos[:, 3, 0] = 1.8125
    chain.frame(initial, chain.all)
    assert not chain.actual.pair_valid[:, -1].any()
    initial.pos[:, 3, 0] -= .09375
    assert not chain.frame(initial, chain.all).any()
    assert chain.actual.pair_valid.sum() == 21
    initial.pos[0, 3, 0] -= .0625
    initial.particle_id[1, 0] = 2**32 + 7
    initial.generation[2, 1] += 1
    initial.valid[3, 0] = False
    support, skin = np.ones(7, np.float32), np.full(7, .25, np.float32)
    support[4], skin[5] = .875, .375
    bits = chain.frame(initial, chain.all, support=support, skin=skin)
    np.testing.assert_array_equal(bits, [True] * 6 + [False])


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7])
def test_two_steps(backend, nenv):
    chain = _Chain(backend, nenv)
    initial = _kernel_scene(chain.plan)
    history = _kernel_scene(chain.plan)
    history.mass[:, 2] = 2.5
    history.material_params[:, 2, 1] = 1.25
    initial.vel[:, 3, 0] = -40
    chain.frame(initial, chain.all, history=history)
    mask = np.arange(nenv) % 2 == 0
    assert not chain.frame(None, mask, advance=True).any()
    assert [2, 3] not in chain.actual.cache_pair[0].tolist()
    np.testing.assert_array_equal(chain.frame(None, mask, advance=True), mask)
    assert [2, 3] in chain.actual.cache_pair[0, chain.actual.pair_valid[0]].tolist()
    assert chain.actual.force[0, 3, 0] != 0


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ['stale', 'cross_env'])
def test_fault_detection(backend, fault):
    from neuron_sim.sph.core.sph_batch_state import kernel as device

    chain = _Chain(backend, 7)
    initial = _kernel_scene(chain.plan)
    chain.frame(initial, chain.all)
    initial.pos[:, 3, 0] = 1.5
    correct = chain.plan.reset(chain.expected, chain.all, initial, 1., .25)
    actual, bits = device.run(chain.leaf, chain.actual, initial, chain.all, 1., .25, launch=chain.launch)
    _check((actual, bits), correct, chain.all)
    if fault == 'stale':
        actual.cache_pair[:] = chain.actual.cache_pair
    else:
        actual.temperature[1] = actual.temperature[0]
    with pytest.raises(AssertionError, match='cache_pair' if fault == 'stale' else 'temperature'):
        _check((actual, bits), correct, chain.all)
