"""Scalar image enumeration and directed pressure sums for periodic SPH.

Run the same physical step in NKI and in trn2 compiler simulation.
"""

import math
from contextlib import nullcontext
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.sph.boundary.sph_periodic_step.reference import sph_periodic_step
from neuron_sim.sph.boundary.sph_periodic_step.reference import sph_periodic_step as numpy_ref
from tests.support import compiled as compiled_support


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def reference_scene(dtype, points, periodic=(True, True, True), nenv=1):
    pos = np.tile(np.array(points, dtype).reshape(-1, 3), (nenv, 1, 1))
    mass = np.ones(pos.shape[:2], dtype) + np.arange(pos.shape[1], dtype=dtype) / 8
    return dict(pos=pos, vel=np.zeros_like(pos), mass=mass, valid=np.ones_like(mass, bool),
                origin=np.zeros(3, dtype), box_size=dtype([2, 3, 4]), periodic=periodic,
                smoothing_length=dtype(0.75), reference_density=dtype(4), pressure_coefficient=dtype(1.5),
                external_force=dtype([0.125, 0, -0.25]), dt=dtype(0.03125), eos='linear')


def _fold(point, turns, data):
    for axis, enabled in enumerate(data['periodic']):
        if enabled:
            low, width = data['origin'][axis], data['box_size'][axis]
            while point[axis] < low:
                point[axis] += width
                turns[axis] -= 1
            while point[axis] >= low + width:
                point[axis] -= width
                turns[axis] += 1


def _images(data):
    choices = [(0, -1, 1) if flag else (0,) for flag in data['periodic']]
    return np.array(list(product(*choices)), data['pos'].dtype) * data['box_size']


def _reference(data, tie_image=None):
    pos, vel, mass, valid = (data[name] for name in ('pos', 'vel', 'mass', 'valid'))
    nenv, size = mass.shape
    dtype = pos.dtype.type
    images = _images(data)
    edges = list(combinations(range(size), 2))
    pairs = np.tile(np.array(edges, np.int32).reshape(-1, 2), (nenv, 1, 1))
    enabled = np.zeros(pairs.shape[:2], bool)
    displacement = np.zeros((*enabled.shape, 3), dtype)
    grad = np.zeros_like(displacement)
    pair_force = np.zeros((*pairs.shape, 3), dtype)
    force, total = np.zeros_like(pos), np.zeros_like(pos)
    count = np.zeros_like(mass, np.int32)
    density, pressure = np.zeros_like(mass), np.zeros_like(mass)
    wrapped, new_pos, new_vel = pos.copy(), pos.copy(), vel.copy()
    turns = data.get('crossings', np.zeros_like(pos, np.int64)).astype(np.int64)
    bad = valid & (~np.isfinite(mass) | (mass <= 0))
    radius = data['smoothing_length']
    norm = dtype(315 / (64 * math.pi)) / (radius * radius * radius)
    rest = np.broadcast_to(data['reference_density'], mass.shape)
    stiffness = np.broadcast_to(data['pressure_coefficient'], mass.shape)
    applied = np.broadcast_to(data['external_force'], pos.shape)
    steps = np.broadcast_to(data['dt'], (nenv,))
    for env, step in enumerate(steps):
        live = np.flatnonzero(valid[env] & ~bad[env])
        for particle in live:
            _fold(wrapped[env, particle], turns[env, particle], data)
        derivatives = {}
        for src in live:
            key = env, src
            terms = [norm * mass[key]]
            for dst in live:
                if dst == src:
                    continue
                candidates = (wrapped[key] - wrapped[env, dst]) + images
                distances = np.sum(candidates * candidates, axis=1)
                best = np.argmin(distances)
                offset = candidates[best]
                if tie_image is not None:
                    offset = tie_image if src < dst else -tie_image
                if src < dst:
                    displacement[env, edges.index((src, dst))] = offset
                if distances[best] >= radius * radius:
                    continue
                base = 1 - distances[best] / (radius * radius)
                terms.append(norm * (base * base * base) * mass[env, dst])
                derivatives[src, dst] = (-6 * norm / (radius * radius)) * (base * base) * offset
            density[key] = sum(sorted(terms))
            pressure[key] = stiffness[key] * (density[key] - rest[key])

        for src in live:
            key = env, src
            for dst in live:
                if (src, dst) not in derivatives:
                    continue
                slot = edges.index(tuple(sorted((src, dst))))
                enabled[env, slot] = True
                if src < dst:
                    grad[env, slot] = derivatives[src, dst]
                coeff = sum(pressure[env, idx] / (density[env, idx] * density[env, idx]) for idx in (src, dst))
                endpoint = -mass[key] * mass[env, dst] * coeff * derivatives[src, dst]
                pair_force[env, slot, int(src > dst)] = endpoint
                force[key] += endpoint
                count[key] += 1
            total[key] = force[key] + applied[key]
            new_vel[key] += step * (total[key] / mass[key])
            new_pos[key] = wrapped[key] + step * new_vel[key]
            _fold(new_pos[key], turns[key], data)
    return dict(wrapped_pos=wrapped, pair=pairs, pair_valid=enabled, displacement=displacement,
                density=density, pressure=pressure, grad_i=grad, pair_force=pair_force, force=force,
                total_force=total, count=count, bad_mass=bad, pos=new_pos, vel=new_vel, crossings=turns)


def _check(data, ties=False):
    before = {name: value.copy() for name, value in data.items() if isinstance(value, np.ndarray)}
    with np.errstate(all='raise'):
        result = sph_periodic_step(**data)
    for name, value in before.items():
        assert_array_equal(data[name], value, strict=True)
    tie_image = None
    if ties and data['pos'].dtype == np.float32:
        first, second = data['pos'][0].astype(np.float64)
        candidates = first - second + _images(data).astype(np.float64)
        squared = np.sum(candidates**2, axis=1)
        legal = candidates[squared == squared.min()]
        assert len(legal) == 8
        matching = legal[np.all(legal == result['displacement'][0, 0], axis=1)]
        assert len(matching) == 1
        tie_image = matching[0].astype(np.float32)
    expected = _reference(data, tie_image)
    if data['pos'].dtype == np.float32:
        squared = np.sum(expected['displacement'].astype(np.float64)**2, axis=-1)
        threshold = float(data['smoothing_length'])**2
        near = np.count_nonzero(abs(squared - threshold) < 16 * np.finfo(np.float32).eps * (threshold + 1))
        assert near * 100 <= squared.size
    for name, value in expected.items():
        assert_array_equal(result[name], value, strict=True, err_msg=name)
    assert_array_equal(result['pair_force'][:, :, 0], -result['pair_force'][:, :, 1])
    return result


@pytest.mark.parametrize('axes', [1, 2, 3])
def test_seams(dtype, axes):
    data = reference_scene(dtype, [[0.125] * 3, [0.125] * 3])
    data['pos'][0, 1, :axes] = data['box_size'][:axes] - dtype(0.125)
    result = _check(data)
    assert result['pair_valid'].sum() == 1
    assert np.count_nonzero(result['force'][0, 0]) == axes


@pytest.mark.parametrize('periodic', [(True, False, True), (False, False, False)])
def test_open_axes(dtype, periodic):
    data = reference_scene(dtype, [[0, -3, 0], [1.875, -3, 3.875], [0, 0, 0]], periodic)
    data['vel'][:, :, 1] = 256
    result = _check(data)
    assert result['pair_valid'].sum() == int(periodic[0])
    assert_array_equal(result['crossings'][:, :, 1], 0)


def test_half_box(dtype):
    data = reference_scene(dtype, [[1, 0, 2], [0, 1.5, 0]])
    data['smoothing_length'] = dtype(4)
    result = _check(data, ties=True)
    assert_array_equal(result['count'], 1)


def test_near_half_box(dtype):
    data = reference_scene(dtype, [[0, 0, 0], [0.999, 0, 0], [1.001, 0, 0]])
    data['smoothing_length'] = dtype(1.25)
    result = _check(data)
    assert result['displacement'][0, 0, 0] < 0 < result['displacement'][0, 1, 0]


def test_many_images_and_coincidence(dtype):
    data = reference_scene(dtype, [[0, 0, 0], [2, -6, 4], [1.75, 0, 0], [-4, 6.25, 12]])
    data['smoothing_length'] = dtype(6)
    result = _check(data)
    assert result['pair_valid'].sum() == 6
    assert_array_equal(result['count'], 3)
    assert_array_equal(result['pair_force'][0, 0], 0)


def test_support_boundary(dtype):
    data = reference_scene(dtype, [[0, 0, 0], [1.25, 0, 0], [1.26, 0, 0], [1.24, 0, 0]] +
                           [[0, 10 * idx, 0] for idx in range(1, 13)], (True, False, False))
    result = _check(data)
    assert_array_equal(result['pair_valid'][0, :3], [False, True, False])


def test_upper_face(dtype):
    data = reference_scene(dtype, [[0, 0, 0]])
    data.update(origin=dtype([0.2, -0.7, 1.5]), box_size=dtype([0.1, 0.4, 0.7]), dt=dtype(0))
    data['pos'][0, 0] = data['origin'] + data['box_size']
    result = sph_periodic_step(**data)
    assert_array_equal(result['wrapped_pos'][0, 0], data['origin'], strict=True)
    assert_array_equal(result['pos'], result['wrapped_pos'])
    assert_array_equal(result['crossings'], 1)


def test_pressure_crossing(dtype):
    data = reference_scene(dtype, [[0.0625, 0, 0], [1.9375, 0, 0]])
    data.update(dt=dtype(0.125), reference_density=dtype(100), external_force=dtype(0))
    result = _check(data)
    assert_array_equal(result['crossings'][0, :, 0], [-1, 1])


@pytest.mark.parametrize('points', [[], [[-4, 3, 8]]])
def test_no_pairs(dtype, points):
    data = reference_scene(dtype, points)
    data['dt'] = dtype(0)
    assert _check(data)['pair'].shape == (1, 0, 2)


def test_translation(dtype):
    data = reference_scene(dtype, [[-1.875, 2, 5], [-0.125, 4.875, 8.75], [-1.75, 2.125, 5.25]])
    data['origin'] = dtype([-2, 2, 5])
    original = _check(data)
    shifts = np.array([[[3, -1, 2], [0, -4, 3], [-5, 2, 1]]], np.int32)
    data['pos'] += shifts * data['box_size']
    translated = _check(data)
    for field, value in original.items():
        assert_array_equal(translated[field], value + shifts if field == 'crossings' else value)


def test_disabled_particles(dtype):
    data = reference_scene(dtype, [[2.25, 0, 0]] * 6)
    data['mass'][0, 1:] = [0, -1, np.nan, np.inf, 1]
    data['valid'][0, -1] = False
    data['vel'].fill(1)
    data['crossings'] = np.full_like(data['pos'], -2, dtype=np.int32)
    result = _check(data)
    assert_array_equal(result['bad_mass'], [[False, True, True, True, True, False]])
    assert_array_equal(result['crossings'][0, 1:], -2)


@pytest.mark.parametrize('nenv', [7, 129])
def test_batch(dtype, nenv):
    data = reference_scene(dtype, [[0, 0, 0]] * 6, nenv=nenv)
    rng = np.random.default_rng(190)
    data['pos'][:] = rng.integers(-96, 96, data['pos'].shape) / 16
    data['vel'][:] = rng.integers(-80, 80, data['pos'].shape) / 8
    data['mass'] += rng.integers(0, 8, data['mass'].shape).astype(dtype) / 8
    data['valid'][:] = rng.random(data['mass'].shape) > 0.1
    data['dt'] = np.linspace(0, 0.25, nenv, dtype=dtype)
    data['pressure_coefficient'] = np.linspace(1, 2, nenv, dtype=dtype)[:, None]
    data['smoothing_length'] = dtype(1.375)
    _check(data)


def test_continuous_crossings(dtype):
    data = reference_scene(dtype, [[0, 0, 0], [1.875, 0, 0], [0.25, 2.875, 3.875]])
    data['vel'][0] = [[4.25, -6, 8], [0, 0, 0], [-2, 3, -4]]
    data.update(dt=dtype(1), pressure_coefficient=dtype(0), external_force=dtype(0))
    initial = data['pos'].copy()
    history = []
    for step in range(1, 18):
        result = _check(data)
        history.append(result['pair_valid'][0, 0])
        unwrapped = result['pos'] + result['crossings'] * data['box_size']
        assert_array_equal(unwrapped, initial + step * data['vel'])
        for field in ('pos', 'vel', 'crossings'):
            data[field] = result[field]
    assert sum(np.diff(history)) >= 4


@pytest.mark.parametrize('field,value', [('box_size', [1, 0, 2]), ('origin', [0, np.inf, 0]),
                                         ('periodic', [True]), ('smoothing_length', -1), ('crossings', [0])])
def test_invalid_inputs(dtype, field, value):
    data = reference_scene(dtype, [[0, 0, 0]])
    data[field] = value
    with pytest.raises(ValueError):
        sph_periodic_step(**data)


STATIC = ('origin', 'box_size', 'periodic', 'smoothing_length')


def kernel_scene(points, envs=1):
    pos = np.tile(np.array(points, np.float32), (envs, 1, 1))
    mass = np.ones(pos.shape[:2], np.float32) + np.arange(pos.shape[1], dtype=np.float32) / 8
    return dict(pos=pos, vel=np.zeros_like(pos), mass=mass, valid=np.ones_like(mass, bool),
                origin=np.zeros(3, np.float32), box_size=np.array([2, 3, 4], np.float32), periodic=[True] * 3,
                smoothing_length=.75, reference_density=4., pressure_coefficient=1.5,
                external_force=[.125, 0., -.25], dt=.03125, eos='linear')


def _compare(actual, expected, data):
    assert actual.keys() == expected.keys()
    worst = (0., '', ())
    inactive = ~data['valid'] | expected['bad_mass']
    for name, target in expected.items():
        value = actual[name]
        assert value.shape == target.shape and value.dtype == target.dtype, name
        if target.dtype != np.float32:
            assert_array_equal(value, target, err_msg=name, strict=True)
            continue
        if name in ('pos', 'vel', 'wrapped_pos'):
            assert_array_equal(value[inactive].view(np.uint32), target[inactive].view(np.uint32))
        finite = np.isfinite(target)
        assert_array_equal(np.isfinite(value), finite, err_msg=name)
        assert_array_equal(value[~finite], target[~finite], err_msg=name)
        ratio = np.zeros(target.shape, np.float64)
        reference = target[finite].astype(np.float64)
        ratio[finite] = abs(value[finite] - reference) / ((abs(reference) + 1) * 16 * np.finfo(np.float32).eps)
        if ratio.size and ratio.max() > worst[0]:
            worst = float(ratio.max()), name, tuple(map(int, np.unravel_index(ratio.argmax(), ratio.shape)))
    assert worst[0] <= 1, worst


@pytest.fixture(params=[pytest.param('level1', marks=pytest.mark.simulator),
                        pytest.param('level2', marks=pytest.mark.compiled)])
def run(request, tmp_path):
    from neuron_sim.sph.boundary.sph_periodic_step import kernel
    from tests.support.kernel_contract_checks import simulator_only

    compiled = request.param == 'level2'
    if compiled:
        tools = compiled_support.namespace()

    def check(data, *, frames=1, group=1):
        specs = {name: data[name] for name in STATIC}
        history = []
        width = 128 * group
        envs, particles = data['mass'].shape
        pairs = max(1, particles * (particles - 1) // 2)

        def run_frame(leaf, frame, state):
            batch = 0
            first = {}

            def launch(*inputs):
                nonlocal batch
                if not compiled:
                    outputs = leaf.simulate_batch(*inputs)
                else:
                    folder = tmp_path / f'{frame}-{batch}'
                    folder.mkdir()
                    neff, outputs = tools['compile_trn2'](leaf.function, *inputs, artifacts_dir=str(folder),
                                                         simulate_compiled=True)
                    assert Path(neff) == folder / 'kernel.neff' and Path(neff).stat().st_size > 0
                    log = (folder / 'log-neuron-cc.txt').read_text()
                    assert '--target trn2' in log and 'bir_sim finished' in log
                for index, (name, tile) in enumerate(zip(leaf.writes, outputs, strict=True)):
                    if compiled:
                        assert_array_equal(tile, np.load(folder / 'sg00' / f'output_{index}-birsim.npy'), strict=True)
                    if name in ('pair_valid', 'bad_mass'):
                        assert tile.dtype == np.int32 and np.isin(tile, (0, 1)).all()
                    integer = name in ('pair_valid', 'bad_mass', 'count', 'pair', 'crossings')
                    assert tile.dtype == (np.int32 if integer else np.float32)
                    pair_fields = ('pair_valid', 'pair', 'pair_force', 'grad_i', 'displacement')
                    rows = pairs if name in pair_fields else particles
                    columns = {'pair': 2, 'pair_valid': 1, 'pair_force': 6, 'density': 1, 'pressure': 1,
                               'count': 1, 'bad_mass': 1, 'crossings': 6}.get(name, 3)
                    assert tile.shape == (128, group, rows, columns)
                    flat = tile.reshape(width, rows, columns)
                    if not batch:
                        first[name] = flat[0].copy()
                    valid = min(width, envs - batch * width)
                    if valid < width:
                        assert_array_equal(flat[valid:], np.broadcast_to(first[name], flat[valid:].shape))
                batch += 1
                return outputs

            packed = kernel.pack(**{name: value for name, value in state.items() if name not in STATIC})
            result = kernel.execute(leaf, packed, launch)
            assert batch == (envs + width - 1) // width
            return result

        for frame in range(frames):
            expected = numpy_ref(**data)
            with nullcontext() if compiled else simulator_only():
                if not frame:
                    leaf = kernel.build(particles, group, **specs)
                result = run_frame(leaf, frame, data)
            _compare(result, expected, data)
            history.append(result)
            data = dict(data, **{name: result[name] for name in ('pos', 'vel', 'crossings')})
        return history if frames > 1 else result

    return check


def test_corner_and_full_support(run):
    data = kernel_scene([[0, 0, 0], [1.875, 2.875, 3.875], [2, -6, 4], [-4, 6.25, 12]])
    data['smoothing_length'] = 6.
    result = run(data)
    assert_array_equal(result['count'], 3)
    assert_array_equal(result['displacement'][0, 0], [.125] * 3)
    assert_array_equal(result['pair_force'][0, 1], 0)


def test_half_ties_open_axis_and_cutoff(run):
    data = kernel_scene([[0, -3, 0], [1, -3, 0], [1.25, -3, 0], [1.26, -3, 0], [1.24, -3, 0], [0, 0, 0]])
    data['periodic'] = [True, False, True]
    data['vel'][:, :, 1] = 256
    result = run(data)
    assert_array_equal(result['pair_valid'][0, :5], [False, False, True, False, False])
    assert result['displacement'][0, 0, 0] == -1
    assert_array_equal(result['crossings'][:, :, 1], 0)


def test_pressure_commit(run):
    data = kernel_scene([[.0625, 0, 0], [1.9375, 0, 0]])
    data.update(dt=.125, reference_density=100., external_force=0.)
    result = run(data)
    assert_array_equal(result['crossings'][0, :, 0], [-1, 1])
    assert_array_equal(result['force'][:, 0], -result['force'][:, 1])


def test_rebind_frames(run):
    data = kernel_scene([[0, 0, 0], [1.875, 0, 0], [.25, 2.875, 3.875]])
    data['vel'][0] = [[4.5, -6, 8], [0, 0, 0], [-2, 3, -4]]
    data.update(dt=1., pressure_coefficient=0., external_force=0.)
    history = run(data, frames=3)
    assert_array_equal([state['pair_valid'][0, 0] for state in history], [True, True, False])
    for step, state in enumerate(history, 1):
        unwrapped = state['pos'] + state['crossings'] * data['box_size']
        assert_array_equal(unwrapped, data['pos'] + step * data['vel'])


def test_disabled_and_wide_counters(run):
    data = kernel_scene([[2.25, -1, 4]] * 6, 7)
    data['mass'][:, 1:5] = [0, -1, np.nan, np.inf]
    data['valid'][:, -1] = False
    data['pos'][:, -1, 1] = np.nan
    data['vel'][:, 0] = [-20, 16, 4]
    data['dt'] = .25
    data['crossings'] = np.random.default_rng(119).integers(-2**60, 2**60, data['pos'].shape)
    data['crossings'][0, 0] = [2**32 - 1, 0, 2**31 - 1]
    result = run(data)
    assert_array_equal(result['bad_mass'][0], [False, True, True, True, True, False])
    assert_array_equal(result['crossings'][:, 1:], data['crossings'][:, 1:])


def test_upper_face_singleton(run):
    data = kernel_scene([[0, 0, 0]])
    data.update(origin=np.array([.2, -.7, 1.5], np.float32), box_size=np.array([.1, .4, .7], np.float32), dt=0.)
    data['pos'][0, 0] = data['origin'] + data['box_size']
    result = run(data)
    assert result['pair'].shape == (1, 0, 2)
    assert_array_equal(result['pos'][0, 0], data['origin'])
    assert_array_equal(result['crossings'], 1)


def test_rounded_box_multiples(run):
    data = kernel_scene([[0, 0, 0]], 41)
    data.update(box_size=np.array([.1, .4, .7], np.float32), dt=0.)
    data['pos'][:, 0] = np.arange(-20, 21)[:, None] * data['box_size']
    result = run(data)
    assert_array_equal(result['pos'], result['wrapped_pos'])
    assert np.all((result['pos'] >= 0) & (result['pos'] < data['box_size']))


def test_large_signed_entry_and_commit(run):
    data = kernel_scene([[0, 0, 0]], 7)
    data.update(box_size=np.array([.1, 3., .7], np.float32), periodic=[True, False, True],
                dt=1., external_force=0.)
    periods = np.array([-12000001, -65537, -17, 0, 19, 65539, 11000003], np.float32)
    data['pos'][:, 0] = periods[:, None] * data['box_size']
    data['vel'][:, 0] = np.roll(periods, 2)[:, None] * data['box_size']
    result = run(data)
    assert_array_equal(result['crossings'][..., 1], 0)
    assert np.max(abs(result['crossings'])) > 2**23


@pytest.mark.parametrize('envs,group', [(7, 2), (129, 1)])
def test_mixed_tail(run, envs, group):
    data = kernel_scene([[0, 0, 0]] * 6, envs)
    rng = np.random.default_rng(190)
    data['pos'][:] = rng.integers(-96, 96, data['pos'].shape) / 16
    data['vel'][:] = rng.integers(-80, 80, data['pos'].shape) / 8
    data['mass'] += rng.integers(0, 8, data['mass'].shape).astype(np.float32) / 8
    data['valid'][:] = rng.random(data['mass'].shape) > .1
    data.update(dt=np.linspace(0, .25, envs, dtype=np.float32), smoothing_length=1.375,
                pressure_coefficient=np.linspace(1, 2, envs, dtype=np.float32)[:, None])
    result = run(data, group=group)
    assert not np.array_equal(result['pos'][0], result['pos'][-1])


@pytest.mark.simulator
def test_duplicate_count_detected(run, monkeypatch):
    from neuron_sim.sph.boundary.sph_periodic_step import kernel

    original = kernel.conv.scatter_add_static

    def twice(cx, count, indices, enabled):
        original(cx, count, indices, enabled)
        original(cx, count, indices, enabled)

    monkeypatch.setattr(kernel.conv, 'scatter_add_static', twice)
    with pytest.raises(AssertionError, match='count'):
        run(kernel_scene([[0, 0, 0], [1.875, 0, 0]]))


@pytest.mark.simulator
def test_level1_array_interface():
    from neuron_sim.sph.boundary.sph_periodic_step import kernel
    from tests.support.kernel_contract_checks import simulator_only

    data = kernel_scene([[-1.875, 2, 5], [-.125, 4.875, 8.75], [-1.75, 2.125, 5.25]])
    data['origin'] = [-2., 2., 5.]
    with simulator_only():
        result = kernel.sph_periodic_step(**data)
    _compare(result, numpy_ref(**data), data)
