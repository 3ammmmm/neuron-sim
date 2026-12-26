"""Compare every Newton iterate and the committed state on both CPU-backed levels."""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.fem.core.fem_nonlinear_step.reference import fem_nonlinear_step as numpy_ref
from neuron_sim.fem.core.fem_nonlinear_step.reference import fem_nonlinear_step
from tests.support import compiled
from tests.support.chip_probe import resources


def _kernel_case(name, count):
    reference = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0.25, 0.5, -1]], np.float32)
    tets = np.array([[0, 1, 2, 3], [2, 0, 1, 4]])
    rng = np.random.default_rng(138)
    position = np.tile(reference, (count, 1, 1))
    position[:, 2, 0] = rng.uniform(0.2, 0.8, count)
    velocity = rng.normal(0, 0.15, position.shape).astype(np.float32)
    external = rng.normal(0, 0.25, position.shape).astype(np.float32)
    fixed = np.zeros_like(position, bool)
    fixed[:, 0] = True
    fixed[::2, 2, 1] = True
    valid = np.ones((count, 2), bool)
    valid[1::3, 1] = False
    mass = rng.uniform(0.5, 2, position.shape[:2]).astype(np.float32)
    step = rng.uniform(0.1, 0.3, count).astype(np.float32)
    lame_lambda = np.array([2, 1.5], np.float32)
    lame_mu = np.array([1, 2], np.float32)
    if name == 'singular':
        valid[:, 1] = False
        lame_lambda[0], lame_mu[0] = 0, 6
        step[:] = 1
        fixed[:] = True
        velocity[:] = 0
        external[:] = 0
        position[0] = reference
        mass[0] = 0
        fixed[0, 1, 1] = fixed[0, 2, 0] = False
        external[0, 1, 1], external[0, 2, 0] = 1, 3
        position[1] = 0
        mass[1] = 1
        fixed[1, 1] = False
        external[1, 1] = [1, -1, 2]
    elif name == 'stretch':
        position[:, 1, 0] = 1.875
        fixed[:] = True
        fixed[:, 1, 0] = False
        mass[:, 1] = 0.5
        step[:] = 0.25
    elif name == 'supports':
        fixed[0] = True
        fixed[1] = False
        fixed[2:, 3] = True
        velocity[:, 0, 0] = -0.
    elif name == 'inverted':
        position[:, 3, 2] = -0.75
        position[0] = 0
        velocity[0] = 0
    elif name == 'unresponsive':
        valid[:] = False
        mass[:, 2] = 0
        step[0] = 0
        velocity[:, 2, 0] = -0.
    elif name == 'rigid':
        position[:] = reference + 0.25
        fixed[:] = False
        velocity[:] = [0.5, -0.25, 1]
        external[:] = 0
        step[:] = 0.25
    return reference, tets, dict(position=position, velocity=velocity, lame_lambda=lame_lambda, lame_mu=lame_mu,
                                 mass=mass, external_force=external, valid=valid, fixed=fixed, dt=step)


def _compiled(kernel, data, folder):
    from nki import _config

    from neuron_sim.fem.core.fem_nonlinear_step import kernel as fem
    from neuron_sim.runtime import conv as _conv

    helper = compiled.namespace()
    batches = []
    count, nodes = data['position'].shape[:2]
    for index, args in enumerate(kernel.batches(kernel.inputs(**data))):
        artifacts = folder / str(index)
        artifacts.mkdir(parents=True)
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, output = helper['compile_trn2'](kernel.function, *args, artifacts_dir=str(artifacts),
                                                  simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        report = resources(artifacts)
        assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        assert report['instructions']['Vector'] > 0
        batches.append(output)
    assert len(batches) == (count + 127) // 128
    shapes = [(nodes, 3)] * 3 + [(kernel.rounds, nodes, 3)]
    return fem.FemNonlinearStep(*(np.concatenate(parts).reshape(-1, *shape)[:count]
                                  for parts, shape in zip(zip(*batches, strict=True), shapes, strict=True)))


def _kernel_check(actual, expected, data):
    for name, output, target in zip(expected._fields, actual, expected, strict=True):
        assert output.dtype == target.dtype == np.float32 and output.shape == target.shape
        assert np.isfinite(output).all() and np.isfinite(target).all()
        reference = target.astype(np.float64)
        ratio = abs(output - reference) / (16 * np.finfo(np.float32).eps * (abs(reference) + 1))
        worst = tuple(map(int, np.unravel_index(ratio.argmax(), ratio.shape)))
        assert ratio.max() <= 1, (name, worst, ratio.max())
    fixed = data['fixed']
    for name in ('position', 'velocity'):
        assert getattr(actual, name)[fixed].tobytes() == data[name][fixed].tobytes()
    assert not actual.reaction[~fixed].any()
    assert not actual.residual.swapaxes(0, 1)[:, fixed].any()


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('name,count,iterations', [
    ('prediction', 7, 0), ('rigid', 1, 1), ('supports', 7, 1), ('stretch', 1, 2), ('stretch', 7, 4),
    ('inverted', 7, 2), ('unresponsive', 7, 2), ('singular', 2, 1), ('shear', 129, 2), ('consecutive', 7, 3),
])
def test_step(level, name, count, iterations, tmp_path, monkeypatch):
    from neuron_sim.fem.core.fem_nonlinear_step import kernel as fem
    from neuron_sim.runtime import conv as _conv
    from tests.support.kernel_contract_checks import simulator_only

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    reference, tets, data = _kernel_case(name, count)
    kernel = fem.build(reference, tets, iterations)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    control = data.copy()
    for step in range(2 if name == 'consecutive' else 1):
        expected = numpy_ref(reference, tets, **control, iterations=iterations)
        if level == 'nki':
            with simulator_only():
                actual = kernel.run(**data)
        else:
            actual = _compiled(kernel, data, tmp_path / str(step))
        _kernel_check(actual, expected, data)
        if name == 'singular':
            np.testing.assert_array_equal(actual.velocity[0, [1, 2], [1, 0]], [1, 1])
            assert actual.velocity[1].tobytes() == data['velocity'][1].tobytes()
        if name == 'unresponsive':
            assert actual.velocity[:, 2].tobytes() == data['velocity'][:, 2].tobytes()
            assert actual.position[0].tobytes() == data['position'][0].tobytes()
            assert actual.velocity[0].tobytes() == data['velocity'][0].tobytes()
        if name == 'rigid':
            assert not actual.residual.any()
        if name == 'consecutive':
            for state, result in ((data, actual), (control, expected)):
                state.update(position=result.position, velocity=result.velocity,
                             external_force=-state['external_force'])


@pytest.mark.simulator
def test_nki_reject_frozen_tangent(monkeypatch):
    from neuron_sim.fem.core.fem_nonlinear_step import kernel as fem

    reference, tets, data = _kernel_case('stretch', 1)
    expected = numpy_ref(reference, tets, **data, iterations=2)
    original = fem._tangent
    frozen = None

    def freeze(cx, *args):
        nonlocal frozen
        if frozen is None:
            frozen = original(cx, *args)
        return cx.binary('copy', frozen)

    monkeypatch.setattr(fem, '_tangent', freeze)
    wrong = fem.build(reference, tets, 2).run(**data)
    np.testing.assert_array_equal(wrong.residual[:, :1], expected.residual[:, :1])
    assert abs(wrong.position[0, 1, 0] - expected.position[0, 1, 0]) > 0.001
    with pytest.raises(AssertionError, match='position'):
        _kernel_check(wrong, expected, data)


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _case(dtype, count=1):
    reference = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0.25, 0.5, -1]], dtype)
    position = np.tile(reference, (count, 1, 1))
    return dict(
        reference=reference, tets=np.array([[0, 1, 2, 3], [2, 0, 1, 4]]), position=position,
        velocity=np.zeros_like(position), lame_lambda=np.array([2, 1.5], dtype), lame_mu=np.array([1, 2], dtype),
        mass=np.tile(np.array([1, 0.5, 1.25, 2, 0.75], dtype), (count, 1)), external_force=np.zeros_like(position),
        valid=np.ones((count, 2), bool), fixed=np.zeros_like(position, bool), dt=np.full(count, 0.25, dtype),
        iterations=3,
    )


def _assemble(data, env, current):
    force = data['external_force'][env].astype(float)
    stiffness = np.zeros((current.size, current.size))
    for elem in np.flatnonzero(data['valid'][env]):
        nodes = data['tets'][elem]
        affine = np.column_stack((np.ones(4), data['reference'][nodes]))
        volume = abs(np.linalg.det(affine)) / 6
        basis = np.linalg.inv(affine)[1:].T
        gradient = current[nodes].T @ basis
        metric = gradient.T @ gradient - np.eye(3)
        lam, mu = float(data['lame_lambda'][elem]), float(data['lame_mu'][elem])
        stress = mu * metric + lam * np.trace(metric) * np.eye(3) / 2
        mapped = basis @ gradient.T
        force[nodes] -= volume * basis @ stress @ gradient.T
        blocks = np.kron(basis @ stress @ basis.T, np.eye(3))
        blocks += mu * np.kron(basis @ basis.T, gradient @ gradient.T)
        blocks += lam * np.outer(mapped, mapped) + mu * np.einsum('aj,bi->aibj', mapped, mapped).reshape(12, 12)
        indices = (3 * nodes[:, None] + np.arange(3)).ravel()
        stiffness[np.ix_(indices, indices)] += volume * blocks
    return force, stiffness


def _dense(data, env, freeze=False):
    old = data['position'][env].astype(float)
    velocity = data['velocity'][env].astype(float)
    fixed = data['fixed'][env]
    free = ~fixed.ravel()
    mass = data['mass'][env, :, None].astype(float)
    step = float(data['dt'][env])
    prediction = np.where(fixed, old, old + step * velocity)
    offset = np.zeros_like(old)
    history = []
    for iteration in range(data['iterations'] + 1):
        current = prediction + offset
        force, stiffness = _assemble(data, env, current)
        imbalance = np.where(fixed, 0, mass * offset - step**2 * force)
        history.append(imbalance / step)
        if iteration == data['iterations']:
            break
        if iteration == 0 or not freeze:
            matrix = np.diag(np.repeat(mass, 3)) + step**2 * stiffness
        offset.ravel()[free] -= np.linalg.solve(matrix[np.ix_(free, free)], imbalance.ravel()[free])
    return current, velocity + offset / step, np.where(fixed, -force, 0), np.stack(history)


def _check(data, reference_data=None):
    snapshots = {key: value.copy() for key, value in data.items() if isinstance(value, np.ndarray)}
    actual = fem_nonlinear_step(**data)
    for key, original in snapshots.items():
        np.testing.assert_array_equal(data[key], original)
    if reference_data is None:
        reference_data = data
    expected = [_dense(reference_data, env) for env in range(len(data['position']))]
    dtype = data['position'].dtype
    for _name, result, batch in zip(actual._fields, actual, zip(*expected, strict=True), strict=True):
        target = np.stack(batch)
        assert result.dtype == dtype and result.shape == target.shape
        limit = (16 if dtype == np.float32 else 128) * np.finfo(dtype).eps * (1 + abs(target))
        ratio = np.max(abs(result - target) / limit)
        assert ratio <= 1
    fixed = data['fixed']
    for name in ('position', 'velocity'):
        assert getattr(actual, name)[fixed].tobytes() == data[name][fixed].tobytes()
    assert not actual.reaction[~fixed].any()
    assert not actual.residual.swapaxes(0, 1)[:, fixed].any()
    return actual


@pytest.mark.parametrize('speed', [0, 0.5])
def test_rigid_translation(dtype, speed):
    data = _case(dtype)
    data['position'] += dtype(0.25)
    data['velocity'][:] = [speed, -speed, 2 * speed]
    result = _check(data)
    np.testing.assert_array_equal(result.position, data['position'] + 0.25 * data['velocity'])
    np.testing.assert_array_equal(result.velocity, data['velocity'])
    assert not result.residual.any()


@pytest.mark.parametrize('iterations', [0, 1, 2, 4])
def test_stretch_relinearizes(dtype, iterations):
    data = _case(dtype)
    data['iterations'] = iterations
    data['position'][0, 1, 0] = 1.875
    data['fixed'][:] = True
    data['fixed'][0, 1, 0] = False
    data['velocity'][0, 0] = [0.5, -0.25, 1]
    data['external_force'][0, 2] = [0.5, 1, -1]
    result = _check(data)
    if iterations == 2:
        frozen = _dense(data, 0, freeze=True)
        assert abs(result.position[0, 1, 0] - frozen[0][1, 0]) > 0.001


@pytest.mark.parametrize('count', [1, 7, 129])
def test_shared_shear_history(dtype, count):
    data = _case(dtype, count)
    rng = np.random.default_rng(38)
    data['position'][:, 2, 0] = rng.uniform(0.2, 0.8, count)
    data['velocity'][:] = rng.normal(0, 0.15, data['velocity'].shape)
    data['external_force'][:] = rng.normal(0, 0.25, data['velocity'].shape)
    data['mass'][:, 1] = rng.uniform(0.5, 2, count)
    data['dt'][:] = rng.uniform(0.1, 0.3, count)
    data['valid'][1::3, 1] = False
    data['fixed'][:, 0] = True
    data['fixed'][::2, 2, 1] = True
    first = _check(data)
    previous = [_dense(data, env) for env in range(count)]
    reference_data = dict(data, position=np.stack([state[0] for state in previous]),
                          velocity=np.stack([state[1] for state in previous]))
    data.update(position=first.position, velocity=first.velocity)
    data['external_force'] *= -1
    second = _check(data, reference_data)
    assert not np.array_equal(first.velocity, second.velocity)


@pytest.mark.parametrize('height', [0, -0.75])
def test_current_collapse_or_inversion(dtype, height):
    data = _case(dtype)
    data['position'][0, 3, 2] = height
    data['position'][0, 1, 0] = 0.875
    data['valid'][0, 1] = False
    _check(data)


def test_degenerate_reference(dtype):
    data = _case(dtype)
    data['reference'][4] = 0
    data['valid'][0, 1] = False
    with pytest.raises(ValueError, match='reference volume'):
        fem_nonlinear_step(**data)


def test_external_only_and_no_response(dtype):
    data = _case(dtype, 2)
    data.update(valid=False, fixed=np.array([True, False, False, False, False]))
    data['dt'][1] = 0
    data['mass'][:, 2] = 0
    data['external_force'][:, :3] = [1, -2, 3]
    data['velocity'][:] = 0.5
    result = fem_nonlinear_step(**data)
    expected = data['velocity'].copy()
    expected[0, 1] += [0.5, -1, 1.5]
    position = data['position'].copy()
    position[0, 1:] += 0.25 * expected[0, 1:]
    np.testing.assert_array_equal(result.velocity, expected)
    np.testing.assert_array_equal(result.position, position)
    np.testing.assert_array_equal(result.reaction[:, 0], -data['external_force'][:, 0])
    np.testing.assert_array_equal(result.residual[0, :, 2], np.tile([-0.25, 0.5, -0.75], (4, 1)))
    assert not result.residual[1].any()


def test_cancelled_tangent(dtype):
    data = _case(dtype)
    data.update(dt=1, mass=1, valid=np.array([True, False]), fixed=np.array([True, False, True, True, True]))
    data['lame_lambda'][0] = 0
    data['lame_mu'][0] = 6
    data['position'][:] = 0
    data['external_force'][0, 1] = [1, -1, 2]
    result = fem_nonlinear_step(**data)
    assert not result.position.any() and not result.velocity.any()
    np.testing.assert_array_equal(result.residual[0, :, 1], np.tile([-1, 1, -2], (4, 1)))
