"""Two-level checks for runtime material axes and shared thermal reactions.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.fem.thermal.fem_directional_expansion.reference import fem_directional_expansion
from neuron_sim.fem.thermal.fem_directional_expansion.reference import fem_directional_expansion as numpy_ref
from tests.support import compiled


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _case(dtype, count=1):
    reference = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=dtype)
    return dict(
        reference=reference, tets=np.array([[0, 1, 2, 3]]), current=np.tile(reference, (count, 1, 1)),
        temperature=np.full((count, 4), 12, dtype=dtype), reference_temperature=np.array([8], dtype=dtype),
        axes=np.array([[[.6, -.8, 0], [.8, .6, 0], [0, 0, 1]]], dtype=dtype),
        alpha=np.array([[.025, -.0125, .01]], dtype=dtype), lame_lambda=np.array([.5], dtype=dtype),
        lame_mu=np.array([.375], dtype=dtype), fixed=np.ones((count, 4, 3), bool),
    )


def _reference_check(actual, expected, scale=None):
    assert actual.shape == expected.shape
    bound = 16 * np.finfo(actual.dtype).eps * (1 + (np.abs(expected) if scale is None else scale))
    ratio = np.abs(actual.astype(np.float64) - expected) / bound
    assert ratio.max() <= 1, ratio.max()


def _verify(case):
    result = fem_directional_expansion(**case)
    assert all(field.dtype == case['current'].dtype for field in result)
    data = {key: value.astype(np.float64) if value.dtype.kind == 'f' else value for key, value in case.items()}
    nodal = np.zeros_like(data['current'])
    scale = np.zeros_like(nodal)
    for elem, nodes in enumerate(data['tets']):
        affine = np.column_stack((np.ones(4), data['reference'][nodes]))
        derivatives = np.linalg.solve(affine, np.eye(4))[1:]
        volume = abs(np.linalg.det(affine)) / 6
        total = data['current'][:, nodes].transpose(0, 2, 1) @ derivatives.T
        centroid = sum(data['temperature'][:, node] for node in nodes) / 4
        delta = centroid - data['reference_temperature'][elem]
        expansion = sum(coeff * np.outer(axis, axis) for coeff, axis in
                        zip(data['alpha'][elem], data['axes'][elem].T, strict=True))
        thermal_strain = delta[:, None, None] * expansion
        thermal = np.eye(3) + thermal_strain
        mechanical = np.linalg.solve(thermal, total.swapaxes(1, 2)).swapaxes(1, 2)
        strain = (np.einsum('eki,ekj->eij', mechanical, mechanical) - np.eye(3)) / 2
        pressure = data['lame_lambda'][elem] * np.trace(strain, axis1=1, axis2=2)
        stress = pressure[:, None, None] * np.eye(3) + 2 * data['lame_mu'][elem] * strain
        pulled = np.linalg.solve(thermal, stress)
        second = np.linalg.solve(thermal, pulled.swapaxes(1, 2))
        first = mechanical @ pulled.swapaxes(1, 2)
        local = -volume * (first @ derivatives).swapaxes(1, 2)
        for actual, expected in zip(result[:8], (centroid, thermal_strain, thermal, mechanical, strain,
                                                 second, first, local), strict=True):
            _reference_check(actual[:, elem], expected)
        nodal[:, nodes] += local
        scale[:, nodes] += np.abs(local)
    fixed = np.broadcast_to(data['fixed'], nodal.shape)
    _reference_check(result.nodal_force, nodal, scale)
    _reference_check(result.reaction, np.where(fixed, -nodal, 0), np.where(fixed, scale, 0))
    np.testing.assert_array_equal(result.reaction[~fixed], 0)
    return result


def test_free_expansion(dtype):
    case = _case(dtype)
    case['fixed'][:] = False
    case['current'][0, 1:] = [[1.004, .072, 0], [.072, 1.046, 0], [0, 0, 1.04]]
    result = _verify(case)
    for field in result[4:]:
        _reference_check(field, np.zeros(field.shape))


def test_fully_constrained_cycle(dtype):
    case = _case(dtype, 5)
    case['temperature'][:] = np.array([8, 12, 8, 4, 8])[:, None]
    result = _verify(case)
    assert result.thermal_strain[1, 0, 0, 1] > 0
    assert result.thermal_strain[3, 0, 0, 1] < 0
    np.testing.assert_array_equal(result.reaction, -result.nodal_force)
    np.testing.assert_array_equal(result.reaction[::2], 0)


@pytest.mark.parametrize('mode', ['isotropic', 'permuted', 'reversed'])
def test_axis_equivalence(dtype, mode):
    case = _case(dtype)
    if mode == 'isotropic':
        case['alpha'][:] = .01
    baseline = _verify(case)
    if mode == 'isotropic':
        case['axes'][0] = np.eye(3)
    elif mode == 'permuted':
        case['axes'] = case['axes'][:, :, [2, 1, 0]]
        case['alpha'] = case['alpha'][:, [2, 1, 0]]
    else:
        case['axes'][:, :, 0] *= -1
    for actual, expected in zip(_verify(case), baseline, strict=True):
        _reference_check(actual, expected.astype(np.float64))


@pytest.mark.parametrize('zero', ['alpha', 'delta'])
def test_no_expansion(dtype, zero):
    case = _case(dtype)
    case['current'][0, 2, 0] = .25
    if zero == 'alpha':
        case['alpha'][:] = 0
    else:
        case['temperature'][:] = [4, 12, 6, 10]
    result = _verify(case)
    np.testing.assert_array_equal(result.thermal_strain, 0)
    np.testing.assert_array_equal(result.thermal_gradient[0, 0], np.eye(3))
    np.testing.assert_array_equal(result.mechanical_gradient[0, 0], case['current'][0, 1:].T)
    assert np.any(result.reaction)


def _rotations(rng, count):
    orthogonal, triangular = np.linalg.qr(rng.normal(size=(count, 3, 3)))
    orthogonal *= np.sign(np.diagonal(triangular, axis1=1, axis2=2))[:, None, :]
    orthogonal[:, :, 0] *= np.sign(np.linalg.det(orthogonal))[:, None]
    return orthogonal


def test_random_material_frames(dtype):
    rng = np.random.default_rng(50051)
    case = _case(dtype)
    case['fixed'] = np.array([True, False, True])
    case['current'][0, 1, 2] = .125
    for frame in _rotations(rng, 32):
        case['axes'][0] = frame
        _verify(case)


@pytest.mark.parametrize('count', [1, 7, 129])
def test_rotated_shared_elements(dtype, count):
    rng = np.random.default_rng(50050)
    reference = np.vstack((_case(dtype)['reference'], [[.25, .5, -1.5], [2, 3, 4]])).astype(dtype)
    current = reference + rng.uniform(-.05, .05, (count, 6, 3))
    current = current @ _rotations(rng, count)
    result = _verify(dict(
        reference=reference, tets=np.array([[0, 1, 2, 3], [0, 1, 2, 4]]), current=current.astype(dtype),
        temperature=rng.uniform(0, 12, (count, 6)).astype(dtype), reference_temperature=np.array([4, 8], dtype),
        axes=_rotations(rng, 2).astype(dtype), alpha=np.array([[.02, -.01, 0], [.005, .015, -.01]], dtype),
        lame_lambda=np.array([.5, .375], dtype), lame_mu=np.array([.25, .5], dtype),
        fixed=rng.random((count, 6, 3)) < .5,
    ))
    np.testing.assert_array_equal(result.nodal_force[:, -1], 0)
    np.testing.assert_array_equal(result.reaction[:, -1], 0)


@pytest.mark.parametrize('bad', [[0, 0, 0], [1.5, 0, 0], [0, 0, 1], [np.nan, 0, 0], [np.inf, 0, 0]])
def test_invalid_axes(dtype, bad):
    case = _case(dtype)
    case['axes'][0, :, 0] = bad
    with pytest.raises(ValueError, match='orthonormal'):
        fem_directional_expansion(**case)


@pytest.mark.parametrize('coeff', [-.25, -.5, np.nan])
def test_invalid_stretch(dtype, coeff):
    case = _case(dtype)
    case['alpha'][0, 1] = coeff
    with pytest.raises(ValueError, match='thermal stretches'):
        fem_directional_expansion(**case)


REFERENCE = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1], [2, 1, 1]], np.float32)
TETS = np.array([[0, 1, 2, 3], [4, 1, 2, 3]], np.int32)
ROTATION = np.array([[.8, -.6, 0], [.6, .8, 0], [0, 0, 1]], np.float32)
LIMIT = 16 * np.finfo(np.float32).eps


def _frame(case, count, cold=False):
    current = np.broadcast_to(REFERENCE, (count, *REFERENCE.shape)).copy()
    temperature = np.full(current.shape[:2], 36, np.float32)
    baseline = np.array([20, 18], np.float32)
    axes = np.stack((ROTATION, ROTATION[[2, 0, 1]]))
    alpha = np.array([[.004, .001, -.002], [.001, .003, .005]], np.float32)
    lame_lambda = np.array([1.5, .8], np.float32)
    lame_mu = np.array([.75, 1.25], np.float32)
    fixed = np.ones_like(current, bool)
    if case == 'free':
        axes[:] = np.eye(3)
        baseline[:] = 20
        alpha[:] = [.0078125, -.00390625, .001953125]
        current *= [1.125, .9375, 1.03125]
        fixed[:] = False
    elif case == 'isotropic':
        alpha[:] = .002
        fixed = np.array([True, False, True])
    elif case != 'constrained':
        phase = np.linspace(-1, 1, count, dtype=np.float32)
        temperature += phase[:, None] * 6 + np.arange(len(REFERENCE), dtype=np.float32)
        current[:, 1, 2] += phase * .0625
        current[:, 2, 0] += .125
        fixed[:, :, 1] = False
        fixed[::2, 1, 1:] = True
        fixed[1::2, 2] = False
        if case == 'rotated':
            current = current @ ROTATION.T
        if cold:
            temperature -= 32
            baseline += 2
            axes = axes[:, :, [2, 0, 1]]
            alpha *= .75
            lame_lambda *= 1.125
            lame_mu *= .875
    return current, temperature, baseline, axes, alpha, lame_lambda, lame_mu, fixed


def _kernel_check(actual, expected, fixed):
    assert actual._fields == expected._fields
    ratios = {}
    for name, got, ref in zip(expected._fields, actual, expected, strict=True):
        assert got.shape == ref.shape and got.dtype == ref.dtype == np.float32
        assert np.isfinite(got).all() and np.isfinite(ref).all()
        scale = np.abs(ref.astype(np.float64))
        if name in ('nodal_force', 'reaction'):
            scale.fill(0)
            np.add.at(scale, (slice(None), TETS), np.abs(expected.element_force.astype(np.float64)))
        ratio = np.abs(got.astype(np.float64) - ref) / ((1 + scale) * LIMIT)
        ratios[name] = float(ratio.max())
        assert ratios[name] <= 1, (name, ratios[name], np.unravel_index(ratio.argmax(), ratio.shape))
    mask = np.broadcast_to(fixed, actual.reaction.shape)
    np.testing.assert_array_equal(actual.reaction[~mask].view(np.uint32), 0)
    np.testing.assert_array_equal(actual.reaction[mask], -actual.nodal_force[mask])
    np.testing.assert_array_equal(actual.nodal_force[:, 5], 0)


def _compiled(program, frame, compiler, folder):
    from neuron_sim.fem.thermal.fem_directional_expansion import kernel as fem

    data = program.inputs(*frame)
    chunks = []
    for batch, args in enumerate(program.batches(data)):
        artifacts = folder / str(batch)
        artifacts.mkdir(parents=True)
        neff, outputs = compiler['compile_trn2'](
            program.function, *args, artifacts_dir=str(artifacts), simulate_compiled=True,
        )
        counts = compiler['instruction_counts'](artifacts)
        assert Path(neff).stat().st_size > 0 and counts['TENSOR_TENSOR'] > 0
        chunks.append(outputs)
    assert len(chunks) == (data.nenv + 127) // 128
    tails = [(2,), *[(2, 3, 3)] * 6, (2, 4, 3), (6, 3), (6, 3)]
    return fem.FemDirectionalExpansion(*(
        np.concatenate(parts).reshape(-1, *tail)[:data.nenv]
        for parts, tail in zip(zip(*chunks, strict=True), tails, strict=True)
    ))


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,count', [
    ('free', 1), ('constrained', 1), ('isotropic', 7), ('rotated', 7), ('switch', 7), ('tail', 129),
])
def test_expansion(level, case, count, tmp_path, monkeypatch):
    from neuron_sim.fem.thermal.fem_directional_expansion import kernel as fem
    from neuron_sim.runtime.conv import CAPACITY
    from tests.support.kernel_contract_checks import simulator_only

    if level == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
        compiler = compiled.namespace()
    program = fem.build(REFERENCE, TETS)
    assert 0 < program.sbuf_peak <= CAPACITY
    for cold in ([False, True] if case == 'switch' else [False]):
        frame = _frame(case, count, cold)
        expected = numpy_ref(REFERENCE, TETS, *frame)
        if level == 'nki':
            with simulator_only():
                actual = program.run(*frame)
        else:
            actual = _compiled(program, frame, compiler, tmp_path / str(cold))
        _kernel_check(actual, expected, frame[-1])
        if case == 'free':
            np.testing.assert_array_equal(actual.element_force, 0)
        elif case == 'constrained':
            assert np.all(np.linalg.norm(actual.element_force[0, :, 1], axis=-1) > 0)
            assert np.any(actual.reaction[0, 1])
        elif case == 'switch':
            trace = np.trace(actual.thermal_strain, axis1=-2, axis2=-1)
            assert np.all(trace < 0) if cold else np.all(trace > 0)
        elif case == 'tail':
            assert not np.array_equal(actual.reaction[0], actual.reaction[128])
