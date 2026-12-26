"""Closed-form and dense matrix checks for reference Rayleigh damping, then both NKI execution paths against
the float32 reference, including tail batches."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.fem.material.fem_rayleigh_loss.reference import fem_rayleigh_loss
from neuron_sim.fem.material.fem_rayleigh_loss.reference import fem_rayleigh_loss as numpy_ref
from tests.support import compiled

_UNIT = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
_TET = np.array([[0, 1, 2, 3]])


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


@pytest.mark.parametrize('motion', ['rest', 'translation', 'rotation'])
def test_rigid_motion(dtype, motion):
    reference = np.array(_UNIT, dtype)
    velocity = np.zeros_like(reference)
    if motion == 'translation':
        velocity[:] = [2, -3, 1]
    if motion == 'rotation':
        velocity[:] = np.cross([3, 1, -2], reference)
    result = fem_rayleigh_loss(reference, _TET, velocity[None], 24, 3, 2, 2, 5)
    np.testing.assert_array_equal(result.stiffness_force, 0)
    np.testing.assert_array_equal(result.mass_force, -2 * velocity[None])
    np.testing.assert_array_equal(result.nodal_force, result.mass_force)
    np.testing.assert_array_equal(result.reaction, 0)
    np.testing.assert_array_equal(result.nodal_power, 2 * (velocity[None] ** 2).sum(axis=2))
    np.testing.assert_array_equal(result.power, [2 * (velocity ** 2).sum()])


def test_local_stretch(dtype):
    reference = np.array(_UNIT, dtype)
    velocity = np.zeros((1, 4, 3), dtype)
    velocity[0, 1, 0] = 3
    result = fem_rayleigh_loss(reference, _TET, velocity, 12, 2, 3, 0, 2, fixed=[True, False, True, False])
    expected = np.array([[[8, 2, 2], [-8, 0, 0], [0, -2, 0], [0, 0, -2]]], dtype)
    np.testing.assert_array_equal(result.mass_force, 0)
    np.testing.assert_array_equal(result.stiffness_force, expected)
    np.testing.assert_array_equal(result.nodal_force, expected)
    np.testing.assert_array_equal(result.reaction, [[[-8, -2, -2], [0, 0, 0], [0, 2, 0], [0, 0, 0]]])
    np.testing.assert_array_equal(result.nodal_power, [[0, 24, 0, 0]])
    np.testing.assert_array_equal(result.power, [24])


def test_moving_support_and_inactive_neighbor(dtype):
    reference = np.array([*_UNIT, [-1, 0, 0]], dtype)
    tets = np.array([[0, 1, 2, 3], [0, 4, 2, 3]])
    velocity = np.zeros((1, 5, 3), dtype)
    velocity[0, :, 0] = [1, 4, 1, 1, np.nan]
    result = fem_rayleigh_loss(
        reference, tets, velocity, [1, np.nan], 2, 3, 0, [2, np.nan],
        valid=[True, False], fixed=[True, False, False, False, False],
    )
    np.testing.assert_array_equal(result.nodal_power, [[-8, 32, 0, 0, 0]])
    np.testing.assert_array_equal(result.power, [24])
    np.testing.assert_array_equal(result.reaction[0, 0], [-8, -2, -2])
    np.testing.assert_array_equal(result.nodal_force[0, 4], 0)


def _matrices(reference, tets, density, lame_lambda, lame_mu, alpha, beta, valid):
    mass = np.zeros((reference.size, reference.size))
    stiffness = np.zeros_like(mass)
    for elem, nodes in enumerate(tets):
        if not valid[elem]:
            continue
        affine = np.column_stack((np.ones(4), reference[nodes]))
        volume = abs(np.linalg.det(affine)) / 6
        gradients = np.linalg.inv(affine)[1:].T
        strain = np.zeros((6, 12))
        for corner, (dx, dy, dz) in enumerate(gradients):
            strain[:, 3 * corner:3 * corner + 3] = [
                [dx, 0, 0], [0, dy, 0], [0, 0, dz], [dy, dx, 0], [0, dz, dy], [dz, 0, dx],
            ]
        elasticity = np.diag([2., 2., 2., 1., 1., 1.]) * lame_mu[elem]
        elasticity[:3, :3] += lame_lambda[elem]
        dofs = (3 * nodes[:, None] + np.arange(3)).ravel()
        block = np.ix_(dofs, dofs)
        mass[block] += np.eye(12) * volume * density[elem] * alpha[elem] / 4
        stiffness[block] += volume * beta[elem] * (strain.T @ elasticity @ strain)
    return mass, stiffness


def _reference_check(actual, expected, scale, dtype):
    assert actual.dtype == dtype and actual.shape == expected.shape
    bound = 16 * np.finfo(dtype).eps * (scale + 1)
    ratio = np.abs(actual.astype(np.float64) - expected) / bound
    assert np.all(ratio <= 1), ratio.max()
    return ratio.max()


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_shared_matrix_action(dtype, nenv):
    reference = np.array([
        [0.2, -0.1, 0.3], [1.5, 0, 0], [0, 1.2, 0.1], [0.1, 0, 1.4],
        [-0.9, 0.2, 0], [0.4, -1.1, 0.1], [3, 4, 5],
    ], dtype)
    tets = np.array([[0, 1, 2, 3], [3, 4, 0, 2], [5, 0, 4, 3]])
    rng = np.random.default_rng(2206)
    velocity = rng.normal(size=(nenv, len(reference), 3)).astype(dtype)
    fixed = rng.random(velocity.shape[:2]) < 0.3
    fixed[:, 0] = True
    valid = rng.random((nenv, len(tets))) > 0.2
    valid[-1] = True
    density = np.array([2, 3.5, 1.7], dtype)
    lame_lambda = np.array([1.1, -0.3, 2.4], dtype)
    lame_mu = np.array([0.7, 1.4, 0.9], dtype)
    region = np.array([1, 0, 1])
    alpha = rng.uniform(0.2, 2, (nenv, 2)).astype(dtype)[:, region]
    beta = np.array([0.8, 0.3], dtype)[region]
    result = fem_rayleigh_loss(reference, tets, velocity, density, lame_lambda, lame_mu, alpha, beta, valid, fixed)
    assert np.all(result.power >= 0)
    np.testing.assert_array_equal(result.reaction[~fixed], 0)
    np.testing.assert_array_equal(result.reaction[fixed], -result.nodal_force[fixed])
    for field in result[:-1]:
        np.testing.assert_array_equal(field[:, -1], 0)

    worst = 0
    for env in range(nenv):
        mass, stiffness = _matrices(reference, tets, density, lame_lambda, lame_mu, alpha[env], beta, valid[env])
        speed = velocity[env].astype(np.float64).ravel()
        damping = mass + stiffness
        force = (-damping @ speed).reshape(-1, 3)
        force_scale = (np.abs(damping) @ np.abs(speed)).reshape(-1, 3)
        work = -force * speed.reshape(-1, 3)
        power = speed @ damping @ speed
        checks = [
            ((-mass @ speed).reshape(-1, 3), (mass @ np.abs(speed)).reshape(-1, 3)),
            ((-stiffness @ speed).reshape(-1, 3), (np.abs(stiffness) @ np.abs(speed)).reshape(-1, 3)),
            (force, force_scale),
            (np.where(fixed[env, :, None], -force, 0), force_scale),
            (work.sum(axis=1), np.abs(work).sum(axis=1)),
            (power, abs(power)),
        ]
        for field, (expected, scale) in zip(result, checks, strict=True):
            worst = max(worst, _reference_check(field[env], expected, scale, dtype))


@pytest.mark.parametrize('mode', ['disabled', 'masked', 'empty'])
def test_no_response(dtype, mode):
    reference = np.array(_UNIT, dtype)
    velocity = np.arange(24, dtype=dtype).reshape(2, 4, 3)
    tets = _TET[:0] if mode == 'empty' else _TET
    coefficient = 0 if mode == 'disabled' else np.nan
    if mode == 'masked':
        velocity[:] = np.nan
    result = fem_rayleigh_loss(
        reference, tets, velocity, 1, 2, 3, coefficient, coefficient, valid=mode != 'masked', fixed=True,
    )
    for field in result:
        assert field.dtype == dtype
        np.testing.assert_array_equal(field, 0)


@pytest.mark.parametrize('bad', [dict(alpha=-1), dict(beta=np.nan), dict(density=-1), dict(lame_mu=-1)])
def test_invalid_material(dtype, bad):
    reference = np.array(_UNIT, dtype)
    parameters = dict(density=1, lame_lambda=2, lame_mu=3, alpha=1, beta=1)
    with pytest.raises(ValueError):
        fem_rayleigh_loss(reference, _TET, reference[None], **(parameters | bad))


CASES = ('rest', 'translation', 'rotation', 'mass', 'stiffness', 'off', 'shared', 'support',
         'masked', 'frame', 'skew', 'tail')


def _case(mode):
    reference = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -2], [3, 2, 1]], np.float32)
    tets = np.array([[0, 1, 2, 3], [2, 0, 1, 4]], np.int32)
    if mode == 'skew':
        reference[1:5] = [[1.2, .1, .3], [.2, 1.4, .1], [-.1, .2, .8], [.4, .1, -1.5]]
    nenv = 129 if mode == 'tail' else (1 if mode in ('rest', 'support') else 7)
    rng = np.random.default_rng(122)
    velocity = rng.uniform(-1, 1, (nenv, len(reference), 3)).astype(np.float32)
    density, lam, mu, alpha, beta = rng.uniform(.25, 3, (5, nenv, len(tets))).astype(np.float32)
    valid = np.ones_like(density, bool)
    fixed = np.zeros(velocity.shape[:2], bool)
    if mode == 'rest':
        velocity.fill(0)
    elif mode == 'translation':
        velocity[:] = [2, -1, 3]
    elif mode == 'rotation':
        velocity[:] = np.cross([1, 3, -2], reference)
    elif mode == 'support':
        valid[:, 1] = False
        velocity[:] = [1, 0, 0]
        velocity[:, 1, 0] = 4
        fixed[:, 0] = True
        alpha.fill(0)
        lam.fill(2)
        mu.fill(3)
        beta.fill(2)
    elif mode == 'masked':
        valid[:, 1] = False
        valid[0] = False
        velocity[:, 4:] = np.nan
        density[~valid] = np.nan
        beta[~valid] = np.inf
    elif mode in ('frame', 'tail'):
        fixed[::2, 1:3] = True
        valid[1::3, 0] = False
        valid[2::5, 1] = False
    if mode in ('mass', 'off'):
        beta.fill(0)
    if mode in ('stiffness', 'off'):
        alpha.fill(0)
    return reference, tets, SimpleNamespace(nenv=nenv, velocity=velocity, density=density, lame_lambda=lam,
                                            lame_mu=mu, alpha=alpha, beta=beta, valid=valid, fixed=fixed)


def _kernel_check(mode, actual, expected, data):
    for name, result, target in zip(expected._fields, actual, expected, strict=True):
        assert result.dtype == target.dtype == np.float32 and result.shape == target.shape
        assert np.isfinite(result).all()
        error = np.abs(result.astype(np.float64) - target)
        ratio = (error / (1 + np.abs(target.astype(np.float64)))).max() / (16 * np.finfo(np.float32).eps)
        assert ratio <= 1, name
        np.testing.assert_array_equal(result[target == 0], 0)
    np.testing.assert_array_equal(actual.reaction[data.fixed], -actual.nodal_force[data.fixed])
    np.testing.assert_array_equal(actual.reaction[~data.fixed], 0)
    if mode == 'support':
        np.testing.assert_array_equal(actual.nodal_power, [[-8, 32, 0, 0, 0, 0]])
        np.testing.assert_array_equal(actual.reaction[0, 0], [-8, -2, -2])
        np.testing.assert_array_equal(actual.power, [24])


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('mode', CASES)
def test_rayleigh(mode, level, tmp_path):
    from neuron_sim.fem.material.fem_rayleigh_loss import kernel as fem
    from neuron_sim.runtime.conv import CAPACITY
    from tests.support.kernel_contract_checks import simulator_only

    reference, tets, data = _case(mode)
    program = fem.build(reference, tets)
    assert program.reads == ('velocity', 'density', 'lame_lambda', 'lame_mu', 'alpha', 'beta', 'valid', 'fixed')
    assert 0 < program.sbuf_peak <= CAPACITY
    if level == 'trn2':
        compile_trn2 = compiled.namespace()['compile_trn2']
    for frame in range(2 if mode == 'frame' else 1):
        if frame:
            data.velocity[:, 2, 1] += .75
            data.density *= 2
            data.alpha[:, 0] = 0
            data.beta[:, 1] *= .25
            data.valid[:] = ~data.valid
            data.fixed[:] = ~data.fixed
        batches = []
        for index, args in enumerate(program.batches(data)):
            if level == 'nki':
                with simulator_only():
                    outputs = program.simulate_batch(*args)
            else:
                folder = tmp_path / f'{frame}-{index}'
                folder.mkdir()
                neff, outputs = compile_trn2(program.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
            batches.append(outputs)
        assert len(batches) == (data.nenv + 127) // 128
        expected = numpy_ref(reference, tets, *(getattr(data, name) for name in program.reads))
        assert program.writes == expected._fields
        fields = [np.concatenate(parts)[:data.nenv].reshape(target.shape)
                  for parts, target in zip(zip(*batches, strict=True), expected, strict=True)]
        _kernel_check(mode, fem.FemRayleighLoss(*fields), expected, data)


@pytest.mark.simulator
def test_nki_grouped_broadcast():
    from neuron_sim.fem.material.fem_rayleigh_loss import kernel as fem
    from tests.support.kernel_contract_checks import simulator_only

    reference, tets, data = _case('tail')
    args = reference, tets, data.velocity, [1, 3], 2, 1, .5, data.beta, data.valid, data.fixed
    with simulator_only():
        actual = fem.fem_rayleigh_loss(*args, G=2)
    _kernel_check('grouped', actual, numpy_ref(*args), data)
