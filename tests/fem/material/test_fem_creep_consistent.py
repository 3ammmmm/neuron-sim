"""Independent affine interpolation, quadrature and full Cartesian dense solves, then device checks for
consistent mass, prescribed motion and creep state commits."""

from itertools import count
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.fem.material.fem_creep_consistent import static as schema
from neuron_sim.fem.material.fem_creep_consistent import reference as numpy_ref
from neuron_sim.fem.material.fem_creep_consistent.static import BINDING
from neuron_sim.fem.material.fem_creep_consistent.reference import fem_creep_consistent as kernel_reference
from tests.support import compiled as compiled_support


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_check(actual, expected, dtype):
    assert actual.dtype == dtype
    assert actual.shape == expected.shape
    bound = 16 * np.finfo(dtype).eps * (1 + np.abs(expected))
    ratio = np.max(np.abs(actual.astype(float) - expected) / bound, initial=0)
    assert ratio <= 1


def _reference_case(dtype, count=1, elements=1):
    reference = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], dtype)[:3 + elements]
    position = np.repeat(reference[None], count, axis=0)
    return dict(reference=reference, tets=np.array([[0, 1, 2, 3], [2, 1, 3, 4]])[:elements],
                density=np.array([12, 18], dtype)[:elements], bulk=np.array([2, 3], dtype)[:elements],
                shear=np.array([1, 2], dtype)[:elements], mobility=np.array([0.5, 0.25], dtype)[:elements],
                dt=0.125, substeps=3, position=position, velocity=np.zeros_like(position),
                external_force=np.zeros_like(position), creep_strain=np.zeros((count, elements, 3, 3), dtype),
                valid=np.ones((count, elements), bool), fixed=np.zeros(position.shape, bool),
                prescribed_velocity=np.zeros_like(position))


def _dense(case, env):
    reference = case['reference'].astype(float)
    position, velocity, force, target, history = (
        case[key][env].astype(float) for key in
        ('position', 'velocity', 'external_force', 'prescribed_velocity', 'creep_strain'))
    dt, rounds = case['dt'], case['substeps']
    mass = np.zeros((position.size, position.size))
    local = np.zeros((len(history), 4, 3))
    nodal = np.zeros_like(position)
    stress = np.zeros_like(history)
    elastic = np.zeros_like(history)
    work = np.zeros(len(history))
    quadrature = (1 - 1 / np.sqrt(5)) / 4 + np.eye(4) / np.sqrt(5)
    for elem, nodes in enumerate(case['tets']):
        if not case['valid'][env, elem]:
            continue
        affine = np.column_stack((np.ones(4), reference[nodes]))
        volume = abs(np.linalg.det(affine)) / 6
        gradients = np.linalg.inv(affine)[1:]
        displacement = position[nodes] - reference[nodes]
        gradient = np.linalg.solve(affine, displacement)[1:]
        strain = (gradient + gradient.T) / 2
        bulk, shear, mobility, density = (float(case[key][elem]) for key in ('bulk', 'shear', 'mobility', 'density'))
        deviator = strain - np.eye(3) * np.trace(strain) / 3 - history[elem]
        decay = 1 - 2 * shear * mobility * dt / rounds
        history[elem] += (1 - decay**rounds) * deviator
        elastic[elem] = strain - history[elem]
        stress[elem] = bulk * np.trace(strain) * np.eye(3) + 2 * shear * decay**rounds * deviator
        work[elem] = (volume * mobility * dt / rounds * np.sum((2 * shear * deviator)**2)
                      * sum(decay**(2 * step) for step in range(rounds)))
        local[elem] = -volume * gradients.T @ stress[elem]
        nodal[nodes] += local[elem]
        dofs = (3 * nodes[:, None] + np.arange(3)).ravel()
        mass[np.ix_(dofs, dofs)] += density * volume / 4 * np.kron(quadrature.T @ quadrature, np.eye(3))
    fixed = case['fixed'][env].ravel()
    supported = mass.diagonal() > 0
    free = supported & ~fixed
    load = (force + nodal).ravel()
    acceleration = np.zeros(position.size)
    acceleration[fixed] = ((target - velocity) / dt).ravel()[fixed]
    rhs = load[free] - mass[np.ix_(free, fixed)] @ acceleration[fixed]
    acceleration[free] = np.linalg.solve(mass[np.ix_(free, free)], rhs)
    inertia = mass @ acceleration
    reaction = np.where(fixed & supported, inertia - load, 0)
    velocity.ravel()[free] += dt * acceleration[free]
    velocity.ravel()[fixed] = target.ravel()[fixed]
    position.ravel()[fixed | free] += dt * velocity.ravel()[fixed | free]
    return (position, velocity, history, elastic, stress, work, local, nodal,
            *(field.reshape(position.shape) for field in (acceleration, inertia, reaction, free, fixed & supported)))


@pytest.mark.parametrize('count,elements', [(1, 1), (7, 2), (129, 2)])
def test_dense_motion(dtype, count, elements):
    case = _reference_case(dtype, count, elements)
    rng = np.random.default_rng(61)
    shape = case['position'].shape
    rotations, _ = np.linalg.qr(np.eye(3) + rng.normal(size=(count, 3, 3)) / 16)
    rotations[:, :, :2] *= -1
    case['position'][:] = case['reference'] @ rotations + rng.normal(size=shape) / 64
    for name in ('external_force', 'velocity', 'prescribed_velocity'):
        case[name][:] = rng.normal(size=shape) / 64
    case['fixed'][:] = rng.random(shape) < 0.35
    case['valid'][:, -1] = np.arange(count) % 5 != 3
    case['creep_strain'][..., 0, 1] = rng.normal(size=(count, elements)) / 128
    case['creep_strain'][..., 1, 0] = case['creep_strain'][..., 0, 1]
    for _ in range(2):
        expected = [_dense(case, env) for env in range(count)]
        saved = {name: value.copy() for name, value in case.items() if isinstance(value, np.ndarray)}
        result = numpy_ref.fem_creep_consistent(**case)
        for name, value in saved.items():
            np.testing.assert_array_equal(case[name], value)
        for actual, rows in zip(result, zip(*expected, strict=True), strict=True):
            if actual.dtype == bool:
                np.testing.assert_array_equal(actual, rows)
            else:
                _reference_check(actual, np.stack(rows), dtype)
        fixed = case['fixed']
        np.testing.assert_array_equal(result.velocity[fixed], case['prescribed_velocity'][fixed])
        np.testing.assert_array_equal(result.position[fixed], (case['position'] + case['dt'] * result.velocity)[fixed])
        np.testing.assert_array_equal(result.reaction[~result.fixed_valid], 0)
        case.update(position=result.position, velocity=result.velocity, creep_strain=result.creep_strain)


def test_corner_load(dtype):
    case = _reference_case(dtype)
    case['external_force'][0, 0, 0] = 0.125
    result = numpy_ref.fem_creep_consistent(**case)
    _reference_check(result.acceleration[0, :, 0], np.array([1., -0.25, -0.25, -0.25]), dtype)
    np.testing.assert_array_equal(result.acceleration[..., 1:], 0)
    np.testing.assert_array_equal(result.reaction, 0)


def test_sustained_force(dtype):
    case = _reference_case(dtype, elements=2)
    case['fixed'][:, :3] = True
    for frame in range(10):
        case['external_force'][0, 4, 0] = 0.125 if frame < 8 else 0
        expected = _dense(case, 0)
        result = numpy_ref.fem_creep_consistent(**case)
        for actual, field in zip(result[:-2], expected[:-2], strict=True):
            _reference_check(actual[0], field, dtype)
        case.update(position=result.position, velocity=result.velocity, creep_strain=result.creep_strain)
    assert np.any(result.creep_strain != 0)
    assert np.any(result.reaction != 0)


@pytest.mark.parametrize('nfixed', [1, 2, 4])
def test_moving_support(dtype, nfixed):
    case = _reference_case(dtype)
    case['fixed'][0, :nfixed, 1] = True
    case['prescribed_velocity'][0, 0, 1] = 0.125
    result = numpy_ref.fem_creep_consistent(**case)
    expected = np.zeros(4)
    expected[0] = 1
    expected[nfixed:] = -1 / (5 - nfixed)
    _reference_check(result.acceleration[0, :, 1], expected, dtype)
    _reference_check(result.reaction[0, :nfixed, 1], (expected[:nfixed] + expected.sum()) / 10, dtype)


def test_loading_and_unloading(dtype):
    case = _reference_case(dtype)
    case.update(fixed=True, substeps=1)
    case['position'][0, 2, 0] = 0.25
    for frame in range(1, 7):
        result = numpy_ref.fem_creep_consistent(**case)
        residual = (1 - 0.875**frame) / 8
        _reference_check(result.creep_strain[0, 0, 0, 1], np.asarray(residual), dtype)
        _reference_check(result.stress[0, 0, 0, 1], np.asarray(0.25 * 0.875**frame), dtype)
        np.testing.assert_array_equal(result.reaction, -result.nodal_force)
        np.testing.assert_array_equal(result.position, case['position'])
        case['creep_strain'] = result.creep_strain
    case['mobility'][:] = 0
    case['position'][0, 2, 0] = 0
    unloaded = numpy_ref.fem_creep_consistent(**case)
    _reference_check(unloaded.stress[0, 0, 0, 1], np.asarray(-2 * residual), dtype)
    case['position'][0, 2, 0] = 2 * residual
    relaxed = numpy_ref.fem_creep_consistent(**case)
    np.testing.assert_array_equal(relaxed.stress, 0)
    np.testing.assert_array_equal(relaxed.creep_strain, result.creep_strain)


def test_material_reordering(dtype):
    case = _reference_case(dtype, 2, 2)
    case['position'][:, 1, 2] = 0.25
    first = numpy_ref.fem_creep_consistent(**case)
    case.update(position=first.position, velocity=first.velocity, creep_strain=first.creep_strain)
    original = numpy_ref.fem_creep_consistent(**case)
    for name in ('tets', 'density', 'bulk', 'shear', 'mobility'):
        case[name] = case[name][::-1]
    case['creep_strain'] = case['creep_strain'][:, ::-1]
    reordered = numpy_ref.fem_creep_consistent(**case)
    for name in original._fields:
        expected = getattr(original, name)
        if name in ('creep_strain', 'elastic_strain', 'stress', 'dissipation', 'element_force'):
            expected = expected[:, ::-1]
        np.testing.assert_array_equal(getattr(reordered, name), expected)


@pytest.mark.parametrize('masked', [True, False])
def test_no_response(dtype, masked):
    case = _reference_case(dtype)
    case['velocity'][:] = 1
    case['external_force'][:] = 2
    case['fixed'][0, 1, 0] = True
    if masked:
        case['valid'][:] = False
        case['creep_strain'][:] = np.nan
        for name in ('bulk', 'density', 'shear', 'mobility'):
            case[name][:] = np.nan
    else:
        case['density'][:] = 0
    result = numpy_ref.fem_creep_consistent(**case)
    np.testing.assert_array_equal(result.position, case['position'])
    np.testing.assert_array_equal(result.velocity, np.where(case['fixed'], 0, 1))
    np.testing.assert_array_equal(result.creep_strain, case['creep_strain'])
    for field in (result.inertia, result.reaction, result.nodal_force, result.stress, result.free, result.fixed_valid):
        np.testing.assert_array_equal(field, 0)


@pytest.mark.parametrize('name', ['density', 'bulk', 'shear', 'mobility'])
@pytest.mark.parametrize('bad', [-1, np.nan])
def test_bad_material(dtype, name, bad):
    case = _reference_case(dtype)
    case[name][:] = bad
    with pytest.raises(ValueError, match='nonnegative'):
        numpy_ref.fem_creep_consistent(**case)


@pytest.mark.parametrize('valid', [True, False])
def test_degenerate_reference(dtype, valid):
    case = _reference_case(dtype)
    case['valid'][:] = valid
    case['reference'][3] = case['reference'][0]
    with pytest.raises(ValueError, match='reference volume'):
        numpy_ref.fem_creep_consistent(**case)


def test_binding():
    assert numpy_ref.BINDING is schema.BINDING
    assert schema.STAGES == ()
    assert schema.BINDING.segment == 'fem_creep_consistent'
    assert schema.BINDING.reads == ('position', 'velocity', 'external_force', 'creep_strain',
                                    'valid', 'fixed', 'prescribed_velocity')
    case = _reference_case(np.float32)
    ports = [case.pop(name) for name in schema.BINDING.reads]
    result = numpy_ref.fem_creep_consistent(*case.values(), *ports)
    assert schema.BINDING.writes == result._fields
    np.testing.assert_array_equal(result.velocity, 0)


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def advance(request, tmp_path, monkeypatch):
    from tests.support.kernel_contract_checks import simulator_only

    if request.param == 'nki':
        def simulate(program, state):
            with simulator_only():
                return program.run(**state)
        return simulate

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    compile_trn2 = compiled_support.namespace()['compile_trn2']
    batches = count()

    def compiled(program, state):
        def launch(*args):
            folder = tmp_path / str(next(batches))
            folder.mkdir()
            neff, outputs = compile_trn2(program.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            for field in outputs[:-2]:
                assert field.dtype == np.float32
            for mask in outputs[-2:]:
                assert mask.dtype == np.int32 and np.isin(mask, [0, 1]).all()
            return outputs

        return program.run(**state, launch=launch)

    return compiled


def _kernel_case(batch=1, elements=1):
    reference = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], np.float32)[:elements + 3]
    tets = np.array([[0, 1, 2, 3], [2, 1, 3, 4]], np.int32)[:elements]
    density, bulk, shear, mobility = np.array([[12, 18], [2, 3], [1, 2], [.5, .25]], np.float32)[:, :elements]
    model = dict(reference=reference, tets=tets, density=density, bulk=bulk, shear=shear, mobility=mobility,
                 dt=.125, substeps=3)
    position = np.repeat(reference[None], batch, axis=0)
    state = dict(position=position, velocity=np.zeros_like(position), external_force=np.zeros_like(position),
                 creep_strain=np.zeros((batch, elements, 3, 3), np.float32), valid=np.ones((batch, elements), bool),
                 fixed=np.zeros(position.shape, bool), prescribed_velocity=np.zeros_like(position))
    return model, state


def _kernel_check(actual, expected, state):
    assert actual._fields == expected._fields == BINDING.writes
    worst = (0., '')
    maximum = 0.
    for name, value, target in zip(BINDING.writes, actual, expected, strict=True):
        assert value.shape == target.shape and value.dtype == target.dtype
        if target.dtype == bool:
            np.testing.assert_array_equal(value, target)
            continue
        assert target.dtype == np.float32
        finite = np.isfinite(target)
        np.testing.assert_array_equal(np.isfinite(value), finite)
        np.testing.assert_array_equal(value[~finite], target[~finite])
        error = np.abs(value[finite].astype(float) - target[finite])
        ratio = (error / (16 * np.finfo(np.float32).eps * (1 + np.abs(target[finite].astype(float))))).max(initial=0.)
        maximum = max(maximum, error.max(initial=0.))
        worst = max(worst, (ratio, name))
        assert ratio <= 1, (name, ratio)
        if name in ('position', 'velocity'):
            np.testing.assert_array_equal(value[~expected.free], target[~expected.free])
        if name in ('creep_strain', 'elastic_strain', 'stress', 'dissipation', 'element_force'):
            np.testing.assert_array_equal(value[~state['valid']], target[~state['valid']])
    np.testing.assert_array_equal(actual.velocity[state['fixed']], state['prescribed_velocity'][state['fixed']])
    np.testing.assert_array_equal(actual.reaction[~expected.fixed_valid], 0.)
    np.testing.assert_array_equal(actual.acceleration[~(state['fixed'] | expected.free)], 0.)


def _frame(advance, program, model, state):
    from neuron_sim.fem.material.fem_creep_consistent import kernel

    assert kernel.BINDING is BINDING and program.reads == BINDING.reads and program.writes == BINDING.writes
    expected = kernel_reference(**model, **state)
    actual = advance(program, state)
    _kernel_check(actual, expected, state)
    state.update(position=actual.position, velocity=actual.velocity, creep_strain=actual.creep_strain)
    return actual


@pytest.mark.simulator
@pytest.mark.parametrize('batch,elements', [(1, 1), (7, 2), (129, 2)])
def test_seed61(advance, batch, elements):
    from neuron_sim.fem.material.fem_creep_consistent import kernel

    model, state = _kernel_case(batch, elements)
    rng = np.random.default_rng(61)
    shape = state['position'].shape
    rotations, _ = np.linalg.qr(np.eye(3) + rng.normal(size=(batch, 3, 3)) / 16)
    rotations[:, :, :2] *= -1
    state['position'][:] = model['reference'] @ rotations + rng.normal(size=shape) / 64
    for name in ('external_force', 'velocity', 'prescribed_velocity'):
        state[name][:] = rng.normal(size=shape) / 64
    state['fixed'][:] = rng.random(shape) < .35
    state['valid'][:, -1] = np.arange(batch) % 5 != 3
    state['creep_strain'][..., 0, 1] = rng.normal(size=(batch, elements)) / 128
    state['creep_strain'][..., 1, 0] = state['creep_strain'][..., 0, 1]
    program = kernel.build(**model)
    for _ in range(2):
        _frame(advance, program, model, state)


@pytest.mark.simulator
@pytest.mark.parametrize('fixed_count', [0, 1, 2, 4])
def test_off_diagonal(advance, fixed_count):
    from neuron_sim.fem.material.fem_creep_consistent import kernel

    model, state = _kernel_case()
    state['fixed'][:, :fixed_count, 1] = True
    state['prescribed_velocity'][:, 0, 1] = .125
    state['external_force'][:, 0, 0] = .125
    result = _frame(advance, kernel.build(**model), model, state)
    bound = 16 * np.finfo(np.float32).eps
    np.testing.assert_allclose(result.acceleration[0, :, 0], [1, -.25, -.25, -.25], rtol=bound, atol=bound)
    if fixed_count:
        expected = np.zeros(4)
        expected[0] = 1
        expected[fixed_count:] = -1 / (5 - fixed_count)
        np.testing.assert_allclose(result.acceleration[0, :, 1], expected, rtol=bound, atol=bound)


@pytest.mark.simulator
@pytest.mark.parametrize('case', ['inactive', 'massless', 'frozen', 'spherical', 'shared', 'reordered',
                                  'partial', 'moving', 'all_fixed', 'skew'])
def test_material(advance, case):
    from neuron_sim.fem.material.fem_creep_consistent import kernel

    model, state = _kernel_case(7, 2)
    state['position'][:, 1, 2] = .25
    state['velocity'][:, 0] = .03125
    state['external_force'][:, 4, 1] = -.125
    state['fixed'][:, 0, 2] = True
    state['prescribed_velocity'][:, 0, 2] = .0625
    if case == 'inactive':
        state['valid'][:] = False
        state['creep_strain'][:] = np.nan
        for name in ('density', 'bulk', 'shear', 'mobility'):
            model[name][:] = np.nan
    elif case == 'massless':
        model['density'][:] = 0
    elif case == 'frozen':
        model['mobility'][:] = 0
        state['creep_strain'][..., 0, 1] = state['creep_strain'][..., 1, 0] = .0625
    elif case == 'spherical':
        state['position'][:] = model['reference'] * 1.125
    elif case == 'reordered':
        for name in ('tets', 'density', 'bulk', 'shear', 'mobility'):
            model[name] = model[name][::-1]
    elif case == 'partial':
        state['valid'][::2, 0] = False
        state['valid'][1::3, 1] = False
        state['creep_strain'][~state['valid']] = np.nan
    elif case == 'moving':
        state['fixed'][:, 1:3, :2] = True
        state['prescribed_velocity'][:, 1:3, :2] = -.03125
    elif case == 'all_fixed':
        state['fixed'][:] = True
    elif case == 'skew':
        model['reference'][1] = [1.25, .125, 0]
        model['dt'] = .07
        model['substeps'] = 2
    result = _frame(advance, kernel.build(**model, G=2 if case == 'shared' else 1), model, state)
    if case in ('frozen', 'spherical', 'inactive'):
        np.testing.assert_array_equal(result.dissipation, 0)
    if case == 'massless':
        assert not result.free.any() and result.stress.any()


@pytest.mark.simulator
def test_history_commit(advance):
    from neuron_sim.fem.material.fem_creep_consistent import kernel

    model, state = _kernel_case()
    model['substeps'] = 1
    program = kernel.build(**model)
    state['fixed'][:] = True
    state['position'][0, 2, 0] = .25
    for frame in (1, 2):
        result = _frame(advance, program, model, state)
        assert result.creep_strain[0, 0, 0, 1] == (1 - .875**frame) / 8
    state['position'][0, 2, 0] = 0
    unloaded = _frame(advance, program, model, state)
    assert unloaded.stress[0, 0, 0, 1] < 0


@pytest.mark.simulator
def test_dynamic_constraints(advance):
    from neuron_sim.fem.material.fem_creep_consistent import kernel

    model, state = _kernel_case(7, 2)
    program = kernel.build(**model)
    for frame in range(4):
        state['fixed'][:] = False
        state['fixed'][:, :3, frame % 3] = True
        state['prescribed_velocity'][:, 0] = .03125 * frame
        state['valid'][::2, 1] = frame != 2
        state['external_force'][:, 4, 0] = .125 if frame < 2 else 0
        result = _frame(advance, program, model, state)
    assert result.creep_strain.any() and result.reaction.any()
