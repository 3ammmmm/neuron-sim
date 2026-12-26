"""Scalar creep histories and independent affine tetrahedron replay, then each resident frame compared to
independent float32 creep history."""

from itertools import count
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.fem.material.fem_creep.reference import fem_creep
from neuron_sim.fem.material.fem_creep.reference import fem_creep as numpy_ref
from tests.support import compiled as compiled_support

_TET = np.array([[0, 1, 2, 3]])
_SHEAR = np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., 0.]])


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _reference_check(actual, expected):
    expected = np.asarray(expected, dtype=np.float64)
    assert actual.shape == expected.shape
    bound = 16 * np.finfo(actual.dtype).eps * (1 + np.abs(expected))
    ratio = np.abs(actual.astype(np.float64) - expected) / bound
    assert np.max(ratio) <= 1, np.max(ratio)


def _unit(dtype, strain, history, dt=0.125, substeps=1, mobility=0.5, valid=True):
    reference = np.vstack((np.zeros(3), np.eye(3))).astype(dtype)
    current = reference @ (np.eye(3) + strain).T
    materials = np.array([[3], [2], [mobility]], dtype=dtype)
    return fem_creep(reference, _TET, current[None].astype(dtype), history, *materials, dt, substeps, valid)


@pytest.mark.parametrize('tau', [-0.125, 0.0625])
def test_constant_stress(dtype, tau):
    history = np.zeros((1, 1, 3, 3), dtype=dtype)
    for frame in range(8):
        total = tau / 4 + frame * tau / 16
        result = _unit(dtype, total * _SHEAR, history)
        _reference_check(result.creep_strain[0, 0], (frame + 1) * tau / 16 * _SHEAR)
        _reference_check(result.stress[0, 0], 0.75 * tau * _SHEAR)
        _reference_check(result.dissipation[0, 0], 2 * tau**2 / (16 * 6))
        history = result.creep_strain


@pytest.mark.parametrize('substeps', [1, 3, 8])
def test_fixed_strain_relaxation(dtype, substeps):
    history = np.zeros((1, 1, 3, 3), dtype=dtype)
    decay = 1 - 0.25 / substeps
    for frame in range(1, 6):
        result = _unit(dtype, _SHEAR / 16, history, substeps=substeps)
        remaining = decay ** (substeps * frame)
        _reference_check(result.stress[0, 0], remaining * _SHEAR / 4)
        _reference_check(result.creep_strain[0, 0], (1 - remaining) * _SHEAR / 16)
        assert result.dissipation.item() > 0
        history = result.creep_strain


@pytest.mark.parametrize('dt,mobility', [(0, 0.5), (0.125, 0)])
def test_elastic_unloading(dtype, dt, mobility):
    initial = np.zeros((1, 1, 3, 3), dtype=dtype)
    loaded = _unit(dtype, _SHEAR / 16, initial)
    np.testing.assert_array_equal(initial, 0)
    history = loaded.creep_strain
    residual = _unit(dtype, _SHEAR / 64, history, dt, mobility=mobility)
    clamped = _unit(dtype, 0 * _SHEAR, history, dt, mobility=mobility)
    for result in (residual, clamped):
        np.testing.assert_array_equal(result.creep_strain[0, 0], _SHEAR / 64)
        np.testing.assert_array_equal(result.dissipation, 0)
    np.testing.assert_array_equal(residual.nodal_force, 0)
    np.testing.assert_array_equal(clamped.stress[0, 0], -_SHEAR / 16)
    _reference_check(clamped.element_force[0, 0], np.array([[-1, -1, 0], [0, 1, 0], [1, 0, 0], [0, 0, 0]]) / 96)


@pytest.mark.parametrize('dilation', [-0.03125, 0., 0.0625])
def test_hydrostatic(dtype, dilation):
    history = (_SHEAR / 32).astype(dtype)[None, None]
    result = _unit(dtype, history[0, 0] + dilation * np.eye(3), history, substeps=5)
    np.testing.assert_array_equal(result.creep_strain, history)
    np.testing.assert_array_equal(result.dissipation, 0)
    np.testing.assert_array_equal(result.stress[0, 0], 9 * dilation * np.eye(3))


def test_pause_and_resume(dtype):
    history = (_SHEAR / 32).astype(dtype)[None, None]
    paused = _unit(dtype, _SHEAR, history, mobility=np.nan, valid=False)
    np.testing.assert_array_equal(paused.creep_strain, history)
    for field in paused[1:]:
        np.testing.assert_array_equal(field, 0)
    resumed = _unit(dtype, -_SHEAR / 32, paused.creep_strain)
    np.testing.assert_array_equal(resumed.creep_strain[0, 0], _SHEAR / 64)


def _replay(reference, tets, current, previous, materials, dt, substeps, valid):
    history = previous.copy()
    elastic = np.zeros_like(history)
    stress = np.zeros_like(history)
    work = np.zeros(valid.shape)
    local = np.zeros((*valid.shape, 4, 3))
    nodal = np.zeros(current.shape)
    for elem, nodes in enumerate(tets):
        basis = np.column_stack((np.ones(4), reference[nodes]))
        gradients = np.linalg.solve(basis, np.eye(4))[1:]
        volume = abs(np.linalg.det(basis)) / 6
        bulk, shear, mobility = materials[:, elem].astype(np.float64)
        lame = bulk - 2 * shear / 3
        for env in np.flatnonzero(valid[:, elem]):
            slot = (env, elem)
            displacement = current[env, nodes].astype(np.float64) - reference[nodes]
            mapping = np.linalg.solve(basis, displacement)[1:]
            strain = (mapping + mapping.T) / 2
            for step in range(substeps + 1):
                elastic[slot] = strain - history[slot]
                stress[slot] = 2 * shear * elastic[slot] + lame * np.trace(elastic[slot]) * np.eye(3)
                if step == substeps:
                    break
                deviator = stress[slot] - np.trace(stress[slot]) / 3 * np.eye(3)
                history[slot] += dt / substeps * mobility * deviator
                work[slot] += volume * mobility * dt / substeps * np.trace(deviator @ deviator)
            for corner, node in enumerate(nodes):
                force = -volume * stress[slot] @ gradients[:, corner]
                local[slot][corner] = force
                nodal[env, node] += force
    return history, elastic, stress, work, local, nodal


@pytest.mark.parametrize('count,substeps', [(1, 2), (7, 1), (129, 5)])
def test_matrix_replay(dtype, count, substeps):
    reference = np.array([[0, 0, 0], [1, .25, 0], [0, 1, .5], [.25, 0, 1], [1, 1, 1], [0, 0, -2]], dtype=dtype)
    tets = np.array([[0, 1, 2, 3], [4, 1, 2, 3], [1, 2, 5, 0]])
    materials = np.array([[3, 1, 2], [1.5, 2, .75], [.4, 0, .8]], dtype=dtype)
    rng = np.random.default_rng(2505)
    history = np.zeros((count, 3, 3, 3), dtype=dtype)
    history[:, 1] = _SHEAR / 64
    expected_history = history.astype(np.float64)
    for frame, dt in enumerate((.125, .25, .0625)):
        current = reference + rng.uniform(-.03, .03, (count, *reference.shape)).astype(dtype)
        valid = (np.arange(count)[:, None] + np.arange(3) + frame) % 7 != 5
        expected = _replay(reference, tets, current, expected_history, materials, dt, substeps, valid)
        saved = history.copy()
        result = fem_creep(reference, tets, current, history, *materials, dt, substeps, valid)
        np.testing.assert_array_equal(history, saved)
        for actual, target in zip(result, expected, strict=True):
            assert actual.dtype == dtype
            _reference_check(actual, target)
        np.testing.assert_array_equal(result.creep_strain[~valid], saved[~valid])
        np.testing.assert_array_equal(result.creep_strain[:, 1], saved[:, 1])
        for field in result[1:-1]:
            np.testing.assert_array_equal(field[~valid], 0)
        assert np.all(result.dissipation >= 0)
        np.testing.assert_array_equal(result.creep_strain, result.creep_strain.swapaxes(-1, -2))
        _reference_check(np.trace(result.creep_strain, axis1=-2, axis2=-1), np.zeros(valid.shape))
        _reference_check(result.nodal_force.sum(axis=1), np.zeros((count, 3)))
        history, expected_history = result.creep_strain, expected[0]


@pytest.mark.parametrize('dt,substeps,mobility', [(-1, 1, 1), (1, 0, 1), (1, 1.5, 1), (1, 1, -1)])
def test_invalid_step_or_material(dtype, dt, substeps, mobility):
    with pytest.raises(ValueError):
        _unit(dtype, _SHEAR, np.zeros((1, 1, 3, 3), dtype=dtype), dt, substeps, mobility)


REST = np.array([[0, 0, 0], [2, 0, 0], [.5, 1, 0], [0, .25, 1], [0, 0, -2], [3, 2, 1]], np.float32)
TETS = np.array([[0, 1, 2, 3], [1, 2, 0, 4]], np.int32)


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('compiler', marks=pytest.mark.compiled)])
def advance(request, tmp_path, monkeypatch):
    from neuron_sim.fem.material.fem_creep import kernel
    from tests.support.kernel_contract_checks import simulator_only

    if request.param == 'nki':
        def simulate(steps, frames, group, args):
            with simulator_only():
                return kernel.build(REST, TETS, steps, group, frames=frames).run(*args)
        return simulate

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    compile_trn2 = compiled_support.namespace()['compile_trn2']
    batches = count()

    def compiled(steps, frames, group, args):
        program = kernel.build(REST, TETS, steps, group, frames=frames)

        def launch(*inputs):
            folder = tmp_path / f'batch-{next(batches)}'
            folder.mkdir()
            neff, outputs = compile_trn2(program.function, *inputs, artifacts_dir=str(folder), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            assert all(output.dtype == np.float32 for output in outputs)
            return outputs

        return program.run(*args, launch=launch)

    return compiled


def _kernel_check(actual, expected, frame, steps):
    for name, value, target in zip(expected._fields, actual, expected, strict=True):
        assert value.dtype == target.dtype == np.float32 and value.shape == target.shape
        assert np.isfinite(value).all() and np.isfinite(target).all()
        scale = np.abs(target.astype(np.float64))
        rounds = 1
        if name == 'nodal_force':
            scale.fill(0)
            np.add.at(scale, (slice(None), TETS), np.abs(expected.element_force.astype(np.float64)))
            rounds = (frame + 1) * steps
        error = np.abs(value.astype(np.float64) - target)
        ratio = error / (16 * np.finfo(np.float32).eps * rounds * (1 + scale))
        assert ratio.max() <= 1, (name, frame, ratio.max())


def _case(mode, envs, frames):
    rng = np.random.default_rng(125 + envs)
    current = REST + rng.uniform(-.12, .12, (envs, frames, *REST.shape)).astype(np.float32)
    history = np.zeros((envs, 2, 3, 3), np.float32)
    bulk, shear, mobility = np.array([[2., .75], [.875, 1.5], [.25, .625]], np.float32)
    valid = np.ones((envs, frames, 2), bool)
    dt = .375
    if mode in ('history', 'disabled', 'pause', 'zero_dt', 'mixed', 'unused'):
        history[..., 0, 1] = history[..., 1, 0] = rng.uniform(-.05, .05, (envs, 2))
        history[..., 0, 0] = .03125
        history[..., 1, 1] = -.03125
    if mode == 'hydrostatic':
        current[:] = REST * 1.125
    elif mode == 'shear':
        current[:] = REST
        current[..., 0] += .125 * REST[:, 1]
    elif mode == 'translation':
        current[:] = REST + np.array([1., -2., 3.], np.float32)
    elif mode == 'zero_dt':
        dt = 0.
    elif mode == 'zero_shear':
        shear[:] = 0
    elif mode == 'zero_bulk':
        bulk[:] = 0
    elif mode == 'disabled':
        valid[:] = False
    elif mode == 'unused':
        valid[..., 1] = False
        mobility[1] = np.nan
    elif mode == 'mixed':
        mobility[0] = 0
        valid[::2, :, 1] = False
        valid[1::3, :, 0] = False
    elif mode == 'pause':
        valid[:, 1] = False
        valid[::2, 2, 0] = False
    elif mode == 'unload':
        current[:, 1] = current[:, 0]
        current[:, 2] = REST
    return current, history, bulk, shear, mobility, dt, valid


@pytest.mark.parametrize('mode,envs,frames,steps,group', [
    ('shear', 1, 1, 1, 1), ('hydrostatic', 7, 1, 3, 1), ('translation', 1, 1, 2, 1),
    ('history', 7, 1, 5, 1), ('mixed', 129, 1, 2, 1), ('disabled', 7, 1, 1, 1),
    ('zero_dt', 7, 1, 2, 1), ('zero_shear', 1, 1, 1, 1), ('zero_bulk', 7, 1, 3, 1),
    ('unused', 7, 1, 1, 1), ('unload', 1, 3, 2, 1), ('pause', 7, 3, 1, 1),
    ('random', 129, 1, 4, 2), ('random', 7, 3, 2, 1), ('mixed', 7, 3, 2, 1),
    ('unload', 129, 3, 2, 2),
])
@pytest.mark.simulator
def test_creep(advance, mode, envs, frames, steps, group):
    from neuron_sim.fem.material.fem_creep import kernel

    current, history, bulk, shear, mobility, dt, valid = _case(mode, envs, frames)
    initial = history.copy()
    poses, mask = (current[:, 0], valid[:, 0]) if frames == 1 else (current, valid)
    result = advance(steps, frames, group, (poses, history, bulk, shear, mobility, dt, mask))
    np.testing.assert_array_equal(history, initial)
    for frame in range(frames):
        active = valid[:, frame]
        expected = numpy_ref(REST, TETS, current[:, frame], history, bulk, shear, mobility, dt, steps, active)
        actual = result if frames == 1 else kernel.FemCreep(*(field[:, frame] for field in result))
        _kernel_check(actual, expected, frame, steps)
        frozen = ~active | (mobility == 0) | (shear == 0) | (dt == 0)
        previous = initial if frame == 0 else result.creep_strain[:, frame - 1]
        np.testing.assert_array_equal(actual.creep_strain[frozen].view(np.uint32), previous[frozen].view(np.uint32))
        for field in actual[1:-1]:
            assert not field[~active].view(np.uint32).any()
        assert not actual.nodal_force[:, -1].view(np.uint32).any()
        assert (actual.dissipation >= 0).all()
        if mode in ('hydrostatic', 'translation'):
            assert not actual.creep_strain.any() and not actual.dissipation.any()
        if mode == 'unload' and frame == 2:
            assert actual.stress.any() and actual.nodal_force.any()
        history = expected.creep_strain


@pytest.mark.simulator
def test_lost_history(advance, monkeypatch):
    from neuron_sim.fem.material.fem_creep import kernel

    original = kernel.emit

    def reset(cx, tets, reference, geometry, steps, current, history, *inputs):
        empty = cx.binary('fill', history, 0.)
        outputs = original(cx, tets, reference, geometry, steps, current, empty, *inputs)
        cx.release(empty)
        return outputs

    current, history, bulk, shear, mobility, dt, valid = _case('unload', 1, 3)
    monkeypatch.setattr(kernel, 'emit', reset)
    result = advance(1, 3, 1, (current, history, bulk, shear, mobility, dt, valid))
    for frame in range(3):
        expected = numpy_ref(REST, TETS, current[:, frame], history, bulk, shear, mobility, dt, 1, valid[:, frame])
        history = expected.creep_strain
    with pytest.raises(AssertionError, match='creep_strain'):
        _kernel_check(tuple(field[:, -1] for field in result), expected, 2, 1)
