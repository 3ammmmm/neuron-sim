"""Independent kinematic and dissipation checks for tetrahedral viscosity, then fieldwise float32 checks shared
by both levels of tetrahedral damping tests: the NKI simulator and the lowered trn2 program in the compiler's
instruction simulator.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.fem.material.fem_viscous_force.reference import fem_viscous_force
from neuron_sim.fem.material.fem_viscous_force.reference import fem_viscous_force as numpy_ref
from tests.support import compiled

_UNIT = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
_TET = np.array([[0, 1, 2, 3]])
_SPIN = np.array([[0, -2, 1], [2, 0, -3], [-1, 3, 0]])
_SHEAR = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]])


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _close(actual, expected, dtype):
    tolerance = 32 * np.finfo(dtype).eps
    np.testing.assert_allclose(actual, expected, rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize('motion', ['rest', 'translation', 'spin'])
def test_rigid_motion(dtype, motion):
    reference = np.array(_UNIT, dtype=dtype)
    current = reference[None] @ np.array([[0, 2, 0], [-1, 1, 0], [0, 0, 0.5]], dtype=dtype) + 2
    velocity = np.zeros_like(current)
    if motion != 'rest':
        velocity[:] = [1, -3, 2]
    if motion == 'spin':
        velocity += current @ _SPIN.astype(dtype).T
    viscosity = np.array([3], dtype=dtype)
    result = fem_viscous_force(reference, _TET, current, velocity, viscosity, viscosity)
    np.testing.assert_array_equal(result.gradient_rate[0, 0], (velocity[0, 1:] - velocity[0, 0]).T)
    for field in result[2:]:
        np.testing.assert_array_equal(field, 0)


@pytest.mark.parametrize(('rate', 'bulk', 'shear', 'stress'), [
    (np.eye(3), 2, 5, 6 * np.eye(3)),
    (-np.eye(3), 2, 0, -6 * np.eye(3)),
    (np.eye(3), 0, 3, np.zeros((3, 3))),
    (_SHEAR, 4, 3, 6 * _SHEAR),
    (_SHEAR, 2, 0, np.zeros((3, 3))),
    (np.diag([3, 0, 0]), 2, 3, np.diag([18, 0, 0])),
    (np.diag([1, 2, 3]), 0, 0, np.zeros((3, 3))),
], ids=['expansion', 'compression', 'shear-only', 'pure-shear', 'bulk-only', 'mixed', 'disabled'])
def test_material_modes(dtype, rate, bulk, shear, stress):
    reference = np.array(_UNIT, dtype=dtype)
    velocity = reference[None] @ rate.astype(dtype).T
    result = fem_viscous_force(
        reference, _TET, reference[None], velocity, np.array([bulk], dtype), np.array([shear], dtype)
    )
    np.testing.assert_array_equal(result.strain_rate[0, 0], rate)
    np.testing.assert_array_equal(result.second_piola[0, 0], stress)
    np.testing.assert_array_equal(result.first_piola[0, 0], stress)
    forces = np.vstack((stress.sum(axis=1), -stress.T)) / 6
    np.testing.assert_array_equal(result.element_force[0, 0], forces)
    np.testing.assert_array_equal(result.nodal_force[0], forces)


def _strain(mapping):
    return (mapping.swapaxes(-1, -2) @ mapping - np.eye(3)) / 2


def _rate(mapping, tangent):
    return (_strain(mapping + tangent) - _strain(mapping - tangent)) / 2


def _potential(mapping, tangent, volume, bulk, shear):
    rate = _rate(mapping, tangent)
    trace = np.trace(rate, axis1=-2, axis2=-1)
    norm_squared = np.sum(rate**2, axis=(-2, -1))
    return volume * (bulk * trace**2 / 2 + shear * (norm_squared - trace**2 / 3))


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_dissipation_derivatives(dtype, nenv):
    reference = np.array([[1, 1, 1], [3, 1, 1], [2, 2, 1], [1, 1.5, 2], [1, 1, -1], [4, 5, 6]], dtype)
    tets = np.array([[0, 1, 2, 3], [1, 2, 0, 4]])
    rng = np.random.default_rng(7007)
    current = reference + rng.integers(-4, 5, (nenv, len(reference), 3)).astype(dtype) / 16
    velocity = rng.integers(-8, 9, current.shape).astype(dtype) / 16
    bulk = np.array([0.75, 1.5], dtype)
    shear = np.array([1, 0.25], dtype)
    valid = np.ones((nenv, 2), dtype=bool)
    valid[1::3, 0] = False
    valid[2::3, 1] = False
    result = fem_viscous_force(reference, tets, current, velocity, bulk, shear, valid)
    for field in result:
        assert field.dtype == dtype
    for field in result[:5]:
        assert field.shape == (nenv, 2, 3, 3)
    assert result.element_force.shape == (nenv, 2, 4, 3)
    assert result.nodal_force.shape == current.shape
    expected = np.zeros_like(current, dtype=np.float64)
    potential = np.zeros(nenv)
    for elem, nodes in enumerate(tets):
        affine = np.column_stack((reference[nodes], np.ones(4)))
        basis = np.linalg.solve(affine, np.eye(4))[:3]
        volume = abs(np.linalg.det(affine)) / 6
        mapping = current[:, nodes].transpose(0, 2, 1) @ basis.T
        tangent = velocity[:, nodes].transpose(0, 2, 1) @ basis.T
        mask = valid[:, elem, None, None]
        rate = _rate(mapping, tangent)
        _close(result.gradient[:, elem], mapping * mask, dtype)
        _close(result.gradient_rate[:, elem], tangent * mask, dtype)
        _close(result.strain_rate[:, elem], rate * mask, dtype)
        pressure = (bulk[elem].item() - 2 * shear[elem].item() / 3) * np.trace(rate, axis1=1, axis2=2)
        stress = (pressure[:, None, None] * np.eye(3) + 2 * shear[elem] * rate) * mask
        _close(result.second_piola[:, elem], stress, dtype)
        _close(result.first_piola[:, elem], mapping @ stress, dtype)
        args = volume, bulk[elem].item(), shear[elem].item()
        potential += valid[:, elem] * _potential(mapping, tangent, *args)
        for local, node in enumerate(nodes):
            for axis in range(3):
                perturbation = np.zeros((4, 3), dtype=complex)
                perturbation[local, axis] = 1e-20j
                perturbed = tangent + perturbation.T @ basis.T
                force = -_potential(mapping, perturbed, *args).imag / 1e-20 * valid[:, elem]
                _close(result.element_force[:, elem, local, axis], force, dtype)
                expected[:, node, axis] += force
    _close(result.nodal_force, expected, dtype)
    _close(result.nodal_force.sum(axis=1), 0, dtype)
    power = np.sum(result.nodal_force * velocity, axis=(1, 2))
    assert np.all(power <= 0)
    _close(power, -2 * potential, dtype)


@pytest.mark.parametrize('stretch', [0, -1])
def test_current_collapse_and_inversion(dtype, stretch):
    reference = np.array(_UNIT, dtype=dtype)
    current = reference[None] * np.array([1, 1, stretch], dtype)
    viscosity = np.array([2], dtype)
    result = fem_viscous_force(reference, _TET, current, reference[None], viscosity, viscosity)
    np.testing.assert_array_equal(result.strain_rate[0, 0], np.diag([1, 1, stretch]))
    assert np.sum(result.nodal_force * reference) < 0


def test_masked_nonfinite_inputs(dtype):
    reference = np.array([*_UNIT, [0, 0, -1]], dtype)
    tets = np.array([[0, 1, 2, 3], [0, 1, 2, 4]])
    current = reference[None].copy()
    current[:, 4] = np.inf
    viscosity = np.array([2, np.inf], dtype)
    with np.errstate(all='raise'):
        result = fem_viscous_force(reference, tets, current, current, viscosity, viscosity, [True, False])
    for field in result[:-1]:
        np.testing.assert_array_equal(field[:, 1], 0)
    np.testing.assert_array_equal(result.nodal_force[0, :4], [[1, 1, 1], [-1, 0, 0], [0, -1, 0], [0, 0, -1]])
    np.testing.assert_array_equal(result.nodal_force[0, 4], 0)


def test_degenerate_reference_even_if_masked(dtype):
    reference = np.array(_UNIT, dtype=dtype)
    reference[3] = reference[0]
    viscosity = np.ones(1, dtype)
    with pytest.raises(ValueError, match='reference volume'):
        fem_viscous_force(reference, _TET, reference[None], reference[None], viscosity, viscosity, False)


CASES = ('rest', 'translation', 'spin', 'shear', 'expansion', 'compression', 'zero', 'bulk_only',
         'collapse', 'inversion', 'shared', 'masked', 'nonfinite', 'dynamic', 'tail', 'skew')


def _case(mode, nenv):
    reference = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1], [3, 2, 1]], np.float32)
    tets = np.array([[0, 1, 2, 3], [1, 2, 0, 4]], np.int32)
    if mode == 'skew':
        reference[1:5] = [[1.2, .1, .2], [.3, 1.3, .1], [.1, .4, .9], [-.3, .2, -1.4]]
    current = np.tile(reference, (nenv, 1, 1))
    velocity = np.zeros_like(current)
    valid = np.ones((nenv, 2), bool)
    bulk = np.array([2, .75], np.float32)
    shear = np.array([3, .25], np.float32)
    if mode in ('rest', 'translation', 'spin'):
        current = current @ np.array([[0, 2, 0], [-1, 1, 0], [0, 0, .5]], np.float32) + 2
        if mode != 'rest':
            velocity[:] = [1, -3, 2]
        if mode == 'spin':
            velocity += current @ np.array([[0, 2, -1], [-2, 0, 3], [1, -3, 0]], np.float32)
    elif mode in ('shear', 'bulk_only'):
        velocity[..., 0] = 2 * current[..., 1]
        if mode == 'bulk_only':
            shear[:] = 0
    elif mode in ('expansion', 'compression', 'collapse', 'inversion'):
        velocity[:] = -current if mode == 'compression' else current
        if mode in ('collapse', 'inversion'):
            current[..., 2] *= 0 if mode == 'collapse' else -1
    else:
        rng = np.random.default_rng(107)
        current += rng.uniform(-.12, .12, current.shape).astype(np.float32)
        velocity[:] = rng.uniform(-.4, .4, current.shape)
        if mode == 'zero':
            bulk[:] = shear[:] = 0
        elif mode == 'masked':
            valid[:, 1] = False
            current[:, 4] = np.inf
            velocity[:, 4] = np.nan
            bulk[1], shear[1] = np.nan, np.inf
        elif mode == 'nonfinite':
            velocity[1, 3, 1] = np.nan
            current[3, 4, 2] = -np.inf
            velocity[5, 1, 0] = np.inf
        elif mode in ('dynamic', 'tail'):
            valid[1::4, 0] = False
            valid[2::4, 1] = False
            valid[3::4] = False
    return reference, tets, current, velocity, bulk, shear, valid


def _compare(name, actual, target, exact):
    assert actual.dtype == target.dtype == np.float32
    assert actual.shape == target.shape
    np.testing.assert_array_equal(actual[exact], target[exact], strict=True)
    finite = np.isfinite(target)
    np.testing.assert_array_equal(np.isfinite(actual), finite)
    np.testing.assert_array_equal(actual[~finite], target[~finite], strict=True)
    values = target[finite].astype(np.float64)
    ratio = np.zeros(target.shape, np.float64)
    ratio[finite] = np.abs(actual[finite] - values) / (1 + np.abs(values))
    index = np.unravel_index(ratio.argmax(), target.shape)
    summary = f'{name} ratio={ratio.max():.12g} env={index[0]} component={tuple(map(int, index[1:]))}'
    assert ratio.max() <= 16 * np.finfo(np.float32).eps, summary


def check(mode, launch, nenv=None, group=1):
    from neuron_sim.fem.material.fem_viscous_force import kernel as fem
    from neuron_sim.runtime.conv import CAPACITY

    if nenv is None:
        nenv = 129 if mode == 'tail' else (1 if mode in ('rest', 'shear', 'expansion') else 7)
    reference, tets, current, velocity, bulk, shear, valid = _case(mode, nenv)
    kernel = fem.build(reference, tets, G=group)
    assert 0 < kernel.sbuf_peak <= CAPACITY
    assert kernel.reads == ('current', 'velocity', 'bulk', 'shear', 'valid')
    assert kernel.instructions['DMA'] == 15 and kernel.instructions['Vector'] > 0
    for frame in range(2 if mode == 'dynamic' else 1):
        if frame:
            valid[:] = ~valid
            bulk[:] = [.5, 1.25]
            shear[:] = [1., 0.]
            current[:, 2, 0] += .25
            velocity[:, 1, 2] -= .5
        data = SimpleNamespace(nenv=nenv, current=current, velocity=velocity, valid=valid,
                               bulk=np.broadcast_to(bulk, valid.shape), shear=np.broadcast_to(shear, valid.shape))
        with np.errstate(invalid='ignore'):
            batches = [launch(kernel, args) for args in kernel.batches(data)]
            expected = numpy_ref(reference, tets, current, velocity, bulk, shear, valid)
        assert len(batches) == (nenv + 128 * group - 1) // (128 * group)
        assert kernel.writes == (*expected._fields, 'valid_out', 'bad_env')
        fields = [np.concatenate(parts).reshape(-1, *parts[0].shape[2:])[:nenv]
                  for parts in zip(*batches, strict=True)]
        np.testing.assert_array_equal(fields[7][..., 0], valid.astype(np.int32), strict=True)
        bad = np.zeros(nenv, bool)
        for name, result, target in zip(expected._fields, fields[:7], expected, strict=True):
            bad |= ~np.isfinite(target).reshape(nenv, -1).all(axis=1)
            exact = ~valid if name != 'nodal_force' else ~valid.any(axis=1)
            if mode in ('rest', 'translation', 'spin', 'shear', 'expansion', 'compression', 'bulk_only'):
                exact = np.ones(nenv, bool)
            if mode == 'zero' and name in ('second_piola', 'first_piola', 'element_force', 'nodal_force'):
                exact = np.ones(nenv, bool)
            _compare(f'{mode}/{frame}/{name}', result.reshape(target.shape), target, exact)
        np.testing.assert_array_equal(fields[8][:, 0, 0], bad.astype(np.int32), strict=True)
        nodal = fields[6]
        local = fields[5].reshape(nenv, len(tets), 4, 3)
        assembled = np.zeros_like(current)
        np.add.at(assembled, (slice(None), tets), local)
        np.testing.assert_array_equal(nodal, assembled, strict=True)
        if mode not in ('masked', 'nonfinite'):
            assert (np.sum(nodal * velocity, axis=(1, 2)) <= 0).all()
        if mode == 'shear':
            np.testing.assert_array_equal(local[0, 0], [[1, 1, 0], [0, -1, 0], [-1, 0, 0], [0, 0, 0]])
        if mode in ('rest', 'translation', 'spin', 'zero', 'bulk_only'):
            np.testing.assert_array_equal(local, 0)


@pytest.mark.simulator
@pytest.mark.parametrize('mode', CASES)
def test_simulated(mode):
    from tests.support.kernel_contract_checks import simulator_only

    def launch(kernel, args):
        with simulator_only():
            return kernel.simulate_batch(*args)

    check(mode, launch)


@pytest.mark.simulator
def test_grouped_wrapper():
    from neuron_sim.fem.material.fem_viscous_force import kernel as fem
    from tests.support.kernel_contract_checks import simulator_only

    args = _case('tail', 257)
    with simulator_only():
        actual = fem.fem_viscous_force(*args, G=2)
    expected = numpy_ref(*args)
    for name in expected._fields:
        _compare(name, getattr(actual, name), getattr(expected, name), ~args[-1].any(axis=1))


@pytest.mark.simulator
def test_invalid_reference_even_if_disabled():
    from neuron_sim.fem.material.fem_viscous_force import kernel as fem

    reference, tets, current, velocity, bulk, shear, _ = _case('rest', 1)
    reference[3] = reference[0]
    with pytest.raises(ValueError, match='reference volume'):
        fem.fem_viscous_force(reference, tets, current, velocity, bulk, shear, False)


@pytest.mark.compiled
@pytest.mark.parametrize('mode', CASES)
def test_compiled(mode, tmp_path, monkeypatch):
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    compiler = compiled.namespace()['compile_trn2']

    def launch(kernel, args):
        folder = tmp_path / f'batch-{len(list(tmp_path.iterdir()))}'
        folder.mkdir()
        neff, result = compiler(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        return result

    check(mode, launch)


def _bad_env_probe(bad_env, rows, width):
    """Run bad_env on one (rows, width) field per partition: two lanes in three hold one NaN or infinity, placed
    so that every row and column is hit; returns the per-lane flags and the expected ones."""
    import nki
    from neuron_sim.runtime import conv
    from neuron_sim.types import Binding
    from tests.support.kernel_contract_checks import simulator_only

    program = conv.unary_kernel(None, Binding('bad_env_probe', ('field',), ('bad_env',)), nki.jit,
                                lambda cx, field, seed, steps: bad_env(cx, (field,)), 1, rows, width, None, 0)
    field = np.random.default_rng(rows * 8 + width).normal(size=(128, 1, rows, width)).astype(np.float32)
    flat = field.reshape(128, rows * width)
    lanes = np.arange(128)
    expected = lanes % 3 != 0
    for lane in lanes[expected]:
        flat[lane, (lane // 3) % flat.shape[1]] = (np.nan, np.inf, -np.inf)[(lane // 3) % 3]
    with simulator_only():
        bad = program.simulate_batch(field)
    return np.asarray(bad).reshape(128) != 0, expected


@pytest.mark.simulator
@pytest.mark.parametrize('width', [1, 3])
@pytest.mark.parametrize('rows', [1, 2, 3, 5, 8, 13])
def test_bad_env_folds_every_row(rows, width):
    """The rows of the count of non-finite entries fold by halving; a non-finite entry in any row
    still raises the flag."""
    from neuron_sim.fem.material.fem_viscous_force import kernel as fem

    flags, expected = _bad_env_probe(fem._bad_env, rows, width)
    np.testing.assert_array_equal(flags, expected)
