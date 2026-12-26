from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.fem.core.fem_budgeted_substeps import reference as numpy_ref
from neuron_sim.fem.core.fem_budgeted_substeps import static
from tests.support import compiled
from tests.support.chip_probe import resources


def _kernel_scene(size=7):
    reference = np.array([[0, 0, 0], [4, 0, 0], [0, 4, 0], [1, 1, 1], [1, 1, -1]], np.float32)
    position = np.tile(reference, (size, 1, 1))
    return dict(reference=reference, tets=np.array([[0, 1, 2, 3], [2, 0, 1, 4]]), position=position,
                velocity=np.zeros_like(position), acceleration=np.zeros_like(position),
                lame_lambda=np.ones(2, np.float32), lame_mu=np.ones(2, np.float32),
                bulk=np.array([.12, .08], np.float32), shear=np.array([.04, .07], np.float32),
                density=np.full((size, 2), 3, np.float32), valid=np.ones((size, 2), bool),
                fixed=np.zeros((size, 5), bool), dt=np.full(size, .5, np.float32), max_substeps=2, safety=.125)


def _error_ratio(name, got, ref):
    target = ref.astype(np.float64)
    ratio = abs(got - target) / (16 * np.finfo(np.float32).eps * (abs(target) + 1))
    assert (ratio <= 1).all(), (name, ratio.max(), ratio.argmax())
    return float(ratio.max())


def _check(actual, expected, scene):
    from neuron_sim.fem.core.fem_budgeted_substeps import kernel as fem

    assert actual._fields == expected._fields == fem.BINDING.writes
    peak = 0.
    for name, got, ref in zip(expected._fields, actual, expected, strict=True):
        assert got.shape == ref.shape and got.dtype == ref.dtype, name
        if ref.dtype != np.float32:
            np.testing.assert_array_equal(got, ref, err_msg=name)
            continue
        peak = max(peak, _error_ratio(name, got, ref))
    held = scene['fixed'] | (expected.substeps == 0)[:, None]
    for name in ('position', 'velocity'):
        np.testing.assert_array_equal(getattr(actual, name)[held].view(np.uint32), scene[name][held].view(np.uint32))
    np.testing.assert_array_equal(actual.external_impulse[expected.substeps == 0], 0.)


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, tmp_path):
    from nki import _config

    from neuron_sim.fem.core.fem_budgeted_substeps import kernel as fem
    from neuron_sim.runtime.conv import CAPACITY
    from tests.support.kernel_contract_checks import simulator_only

    launches = []

    def evaluate(scene, group=1):
        expected = numpy_ref.fem_budgeted_substeps(**scene)
        inputs = scene.copy()
        with simulator_only() if request.param == 'nki' else nullcontext():
            program = fem.build(inputs.pop('reference'), inputs.pop('tets'), inputs.pop('max_substeps'), G=group)
            assert 0 < program.sbuf_peak <= CAPACITY

            def launch(*args):
                folder = tmp_path / str(len(launches))
                launches.append(folder)
                if request.param == 'nki':
                    return program.simulate_batch(*args)
                folder.mkdir()
                compile_trn2 = compiled.namespace()['compile_trn2']
                with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                    neff, results = compile_trn2(program.function, *args, artifacts_dir=str(folder),
                                                 simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
                report = resources(folder)
                assert 0 < report['sbuf_bytes_per_partition'] <= CAPACITY
                return results

            start_batch = len(launches)
            actual = program.run(**inputs, launch=launch)
            assert len(launches) - start_batch == (len(scene['position']) + 128 * group - 1) // (128 * group)
        _check(actual, expected, scene)
        return actual

    return evaluate


@pytest.mark.parametrize('budget', [0, 1, 2, 3])
def test_translation(run, budget):
    scene = _kernel_scene()
    scene.update(max_substeps=budget, dt=np.array([0, .03125, .125, .1875, .25, .3125, .5], np.float32))
    scene['acceleration'][..., 2] = 1
    result = run(scene)
    elapsed = np.minimum(scene['dt'], budget / 8)
    full = np.floor(elapsed * 8)
    tail = elapsed - full / 8
    displacement = full * (full + 1) / 128 + tail * elapsed
    _error_ratio('position', result.position[..., 2], scene['position'][..., 2] + displacement[:, None])
    _error_ratio('external_impulse', result.external_impulse[..., 2], elapsed[:, None] * [4, 4, 4, 2, 2])
    np.testing.assert_array_equal(result.substeps, full + (tail > 0))


def test_blocked(run):
    scene = _kernel_scene()
    scene['valid'][0] = False
    scene['density'][1, 0] = -1
    scene['position'][2, 3, 2] = 0
    scene['velocity'][3, 3, 2] = -8
    scene['bulk'][:] = scene['shear'][:] = 0
    scene['density'][4, 0] = np.nan
    scene['valid'][4, 0] = False
    scene['fixed'][5] = True
    scene['acceleration'][5, :, 0] = 1
    scene['density'][6, 1] = 0
    result = run(scene)
    np.testing.assert_array_equal(result.substeps, [0, 0, 0, 1, 2, 2, 0])
    np.testing.assert_array_equal(result.blocked, [True, True, True, True, False, False, True])
    np.testing.assert_array_equal(result.external_impulse[5, :, 0], [1, 1, 1, .5, .5])


def _deformed(size):
    scene = _kernel_scene(size)
    rng = np.random.default_rng(159)
    for field, scale in [('position', .05), ('velocity', .21), ('acceleration', .47)]:
        scene[field] += rng.normal(0, scale, scene[field].shape).astype(np.float32)
    scene['fixed'][::2, 1] = True
    scene['valid'][1::3, 0] = False
    scene['density'][:] = rng.uniform(1, 4, (size, 2))
    scene['dt'][:] = np.resize([.39, 0, .04, .16, .72, .22, .13], size)
    return scene


@pytest.mark.parametrize('size,group', [(1, 1), (129, 2)])
def test_adaptive(run, size, group):
    result = run(_deformed(size), group)
    assert result.insufficient_budget[0]
    if size > 1:
        assert set(result.substeps) == {0, 1, 2}
        assert result.substeps[-1] > 0


def test_kernel_resume(run):
    scene = _deformed(7)
    whole = numpy_ref.fem_budgeted_substeps(**dict(scene, max_substeps=4))
    first = run(scene)
    scene.update(position=first.position, velocity=first.velocity, dt=first.remaining_dt)
    second = run(scene)
    combined = second._replace(substeps=first.substeps + second.substeps, actual_dt=first.actual_dt + second.actual_dt,
                               external_impulse=first.external_impulse + second.external_impulse)
    _check(combined, whole, scene)
    assert second.substeps[0] and second.substeps[2] == 0


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _scene(dtype, size=1):
    reference = np.array([[0, 0, 0], [4, 0, 0], [0, 4, 0], [1, 1, 1], [1, 1, -1]], dtype)
    position = np.repeat(reference[None], size, axis=0)
    return dict(
        reference=reference, tets=np.array([[0, 1, 2, 3], [2, 0, 1, 4]]), position=position,
        velocity=np.zeros_like(position), lame_lambda=np.ones(2, dtype), lame_mu=np.ones(2, dtype),
        bulk=np.array([0.1, 0.15], dtype), shear=np.array([0.08, 0.05], dtype),
        density=np.full((size, 2), 3, dtype), acceleration=np.zeros_like(position),
        valid=np.ones((size, 2), bool), fixed=np.zeros(position.shape[:2], bool),
        dt=np.full(size, 0.5, dtype), max_substeps=4, safety=0.125,
    )


def _scalar_reference(scene, env):
    position, velocity, acceleration = (
        scene[key][env].astype(float) for key in ('position', 'velocity', 'acceleration')
    )
    impulse = np.zeros_like(position)
    remaining = float(scene['dt'][env])
    elapsed = 0.0
    count = 0
    free = ~scene['fixed'][env]
    identity = np.eye(3)
    while remaining > 0 and count < scene['max_substeps']:
        step = remaining
        internal = np.zeros_like(position)
        external = np.zeros_like(position)
        mass = np.zeros(len(position))
        for elem in np.flatnonzero(scene['valid'][env]):
            nodes = scene['tets'][elem]
            material = float(scene['lame_lambda'][elem])
            shear = float(scene['lame_mu'][elem])
            density = float(scene['density'][env, elem])
            current = np.column_stack((position[nodes], np.ones(4)))
            height = 1 / np.linalg.norm(np.linalg.inv(current)[:3], axis=0).max()
            step = min(step, scene['safety'] * height * np.sqrt(density / (material + 2 * shear)))

            rest = np.column_stack((scene['reference'][nodes], np.ones(4)))
            volume = abs(np.linalg.det(rest)) / 6
            gradients = np.linalg.inv(rest)[:3]
            deformation = position[nodes].T @ gradients.T
            rate = velocity[nodes].T @ gradients.T
            strain = (deformation.T @ deformation - identity) / 2
            change = (rate.T @ deformation + deformation.T @ rate) / 2
            stress = material * strain.trace() * identity + 2 * shear * strain
            stress += float(scene['bulk'][elem]) * change.trace() * identity
            stress += 2 * float(scene['shear'][elem]) * (change - change.trace() * identity / 3)
            internal[nodes] -= volume * (deformation @ stress @ gradients).T
            consistent = density * volume * (np.ones((4, 4)) + np.eye(4)) / 20
            mass[nodes] += consistent.sum(axis=1)
            external[nodes] += consistent @ acceleration[nodes]
        loaded = free & (mass > 0)
        velocity[loaded] += step * (internal + external)[loaded] / mass[loaded, None]
        position[free] += step * velocity[free]
        impulse += step * external
        remaining -= step
        elapsed += step
        count += 1
    return position, velocity, impulse, count, elapsed, remaining, remaining > 0, False, remaining == 0


def _mixed(dtype, size):
    scene = _scene(dtype, size)
    rng = np.random.default_rng(5901)
    scene['position'] += rng.uniform(-0.04, 0.04, scene['position'].shape).astype(dtype)
    scene['velocity'][:] = rng.uniform(-0.18, 0.18, scene['position'].shape)
    scene['acceleration'][:] = rng.uniform(-0.3, 0.3, scene['position'].shape)
    scene['density'][:] = rng.uniform(1.5, 4, (size, 2))
    scene['lame_lambda'][1] = 1.5
    scene['lame_mu'][1] = 0.75
    scene['fixed'][:, 0] = True
    scene['fixed'][::3, 2] = True
    scene['valid'][1::4, 0] = False
    scene['valid'][2::4, 1] = False
    scene['dt'][:] = np.resize([0.31, 0, 0.03, 0.74, 0.18], size)
    return scene


@pytest.mark.parametrize('size', [1, 7, 129])
def test_independent_loop(dtype, size):
    scene = _mixed(dtype, size)
    original = {key: value.copy() for key, value in scene.items() if isinstance(value, np.ndarray)}
    expected = [_scalar_reference(scene, env) for env in range(size)]
    result = numpy_ref.fem_budgeted_substeps(**scene)
    maximum = 0
    for actual, values in zip(result, zip(*expected, strict=True), strict=True):
        target = np.array(values)
        assert actual.shape == target.shape
        if target.dtype.kind == 'f':
            assert actual.dtype == dtype
            ratio = abs(actual - target) / (16 * np.finfo(dtype).eps * (abs(target) + 1))
            assert np.all(ratio <= 1), ratio.max()
            maximum = max(maximum, ratio.max())
        else:
            np.testing.assert_array_equal(actual, target, strict=True)
    for key, value in original.items():
        np.testing.assert_array_equal(scene[key], value)
    for key in ('position', 'velocity'):
        held = scene['fixed'] | (scene['dt'] == 0)[:, None]
        np.testing.assert_array_equal(getattr(result, key)[held], original[key][held])
    if size == 129:
        assert result.complete.any() and result.insufficient_budget.any()
        assert result.substeps[-1] > 0


@pytest.mark.parametrize(('dt', 'budget', 'full', 'tail'), [
    (0, 4, 0, 0), (0.5, 0, 0, 0), (0.5, 4, 4, 0), (0.25, 8, 2, 0),
    (0.03125, 3, 0, 0.03125), (0.3125, 3, 2, 0.0625), (0.3125, 2, 2, 0), (1, 3, 3, 0),
], ids=['zero', 'no-budget', 'exact', 'spare', 'short', 'tail', 'missing-tail-budget', 'capped'])
def test_constant_load(dtype, dt, budget, full, tail):
    scene = _scene(dtype)
    scene.update(dt=dt, max_substeps=budget)
    scene['acceleration'][..., 2] = 1
    result = numpy_ref.fem_budgeted_substeps(**scene)
    elapsed = full / 8 + tail
    displacement = full * (full + 1) / 128 + tail * elapsed
    np.testing.assert_array_equal(result.position, scene['position'] + [0, 0, displacement])
    np.testing.assert_array_equal(result.velocity, scene['acceleration'] * elapsed)
    mass = np.array([4, 4, 4, 2, 2], dtype)
    np.testing.assert_array_equal(result.external_impulse, scene['acceleration'] * mass[:, None] * elapsed)
    assert result.actual_dt.item() == elapsed and result.remaining_dt.item() == dt - elapsed
    assert result.substeps.item() == full + (tail > 0)
    assert result.insufficient_budget.item() == (dt > elapsed)
    assert result.complete.item() == (dt == elapsed) and not result.blocked.item()


def test_rounded_capacity(dtype):
    scene = _scene(dtype, 2)
    capacity = 3 * dtype(0.1)
    scene.update(safety=0.1, max_substeps=3, dt=np.array([capacity, np.nextafter(capacity, dtype(1))]))
    result = numpy_ref.fem_budgeted_substeps(**scene)
    np.testing.assert_array_equal(result.substeps, [3, 3])
    np.testing.assert_array_equal(result.complete, [True, False])
    np.testing.assert_array_equal(result.insufficient_budget, [False, True])
    np.testing.assert_array_equal(result.actual_dt, [capacity, capacity])
    assert result.remaining_dt[0] == 0 < result.remaining_dt[1]


def test_resume(dtype):
    scene = _mixed(dtype, 129)
    whole = numpy_ref.fem_budgeted_substeps(**scene)
    scene['max_substeps'] = 2
    first = numpy_ref.fem_budgeted_substeps(**scene)
    scene.update(position=first.position, velocity=first.velocity, dt=first.remaining_dt)
    second = numpy_ref.fem_budgeted_substeps(**scene)
    for key in ('position', 'velocity', 'remaining_dt', 'blocked', 'insufficient_budget', 'complete'):
        np.testing.assert_array_equal(getattr(second, key), getattr(whole, key))
    np.testing.assert_array_equal(first.substeps + second.substeps, whole.substeps)
    for key in ('actual_dt', 'external_impulse'):
        combined = getattr(first, key) + getattr(second, key)
        target = getattr(whole, key)
        ratio = abs(combined - target) / (16 * np.finfo(dtype).eps * (abs(target) + 1))
        assert np.all(ratio <= 1)


def test_blocked_isolation(dtype):
    scene = _scene(dtype, 6)
    scene['valid'][0] = False
    scene['density'][1, 0] = -1
    scene['position'][2, 3, 2] = 0
    scene['velocity'][3, 3, 2] = -8
    scene['bulk'][:] = scene['shear'][:] = 0
    scene['density'][4, 0] = np.nan
    scene['valid'][4, 0] = False
    scene['fixed'][5] = True
    scene['acceleration'][5, :, 0] = 1
    result = numpy_ref.fem_budgeted_substeps(**scene)
    np.testing.assert_array_equal(result.substeps, [0, 0, 0, 1, 4, 4])
    np.testing.assert_array_equal(result.blocked, [True, True, True, True, False, False])
    np.testing.assert_array_equal(result.remaining_dt, [0.5, 0.5, 0.5, 0.375, 0, 0])
    np.testing.assert_array_equal(result.complete, ~result.blocked)
    assert not result.insufficient_budget.any()
    np.testing.assert_array_equal(result.velocity, scene['velocity'])
    expected = scene['position'].copy()
    expected[3, 3, 2] = 0
    np.testing.assert_array_equal(result.position, expected)
    np.testing.assert_array_equal(result.external_impulse[5, :, 0], [2, 2, 2, 1, 1])


@pytest.mark.parametrize(('key', 'value'), [('max_substeps', -1), ('max_substeps', True), ('max_substeps', 1.5),
                                          ('dt', -0.5), ('dt', np.nan), ('safety', 0), ('safety', 1.1)])
def test_invalid_request(dtype, key, value):
    scene = _scene(dtype)
    scene[key] = value
    with pytest.raises(ValueError):
        numpy_ref.fem_budgeted_substeps(**scene)


def test_binding():
    assert static.STAGES == ()
    assert numpy_ref.BINDING is static.BINDING
    assert static.BINDING.segment == 'fem_budgeted_substeps'
    assert static.BINDING.reads == ('position', 'velocity', 'density', 'acceleration', 'valid', 'fixed', 'dt')
    assert static.BINDING.writes == numpy_ref.FemBudgetedSubsteps._fields
