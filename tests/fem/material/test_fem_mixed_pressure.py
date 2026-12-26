"""Mixed FEM assembly and state updates in NKI and trn2 instruction simulation."""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.fem.material.fem_mixed_pressure.reference import fem_mixed_pressure
from neuron_sim.fem.material.fem_mixed_pressure.reference import fem_mixed_pressure as numpy_ref
from tests.support import compiled as compiled_support


@pytest.fixture(params=[np.float32, np.float64])
def mesh(request):
    dtype = request.param
    reference = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0.25, 0, -2]], dtype)
    return dict(
        reference=reference, tets=np.array([[0, 1, 2, 3], [0, 1, 2, 4]]),
        position=reference[None].copy(), velocity=np.zeros((1, 5, 3), dtype),
        pressure=np.array([[3, -1.5]], dtype), bulk=np.array([4, 6], dtype), shear=np.array([2, 1], dtype),
        inv_mass=np.array([1, 0.5, 2, 1, 0.25], dtype), dt=0.0625,
    )


def check(actual, expected, terms=None):
    scale = np.abs(expected) if terms is None else terms
    factor = 16 if actual.dtype == np.float32 else 128
    bound = factor * np.finfo(actual.dtype).eps * (1 + np.asarray(scale, np.float64))
    error = np.abs(actual.astype(np.float64) - expected)
    assert np.all(error <= bound), np.max(error / bound)


@pytest.mark.parametrize('stretch', [0.5, 1, 1.5])
def test_dilation(mesh, stretch):
    mesh['position'] *= stretch
    mesh['pressure'].fill(0)
    result = fem_mixed_pressure(**mesh, rounds=2, fixed=True)
    target = (1 - stretch**3) * mesh['bulk'].astype(float)[None]
    np.testing.assert_array_equal(result.volume_ratio, stretch**3)
    np.testing.assert_array_equal(result.deviatoric_piola, 0)
    check(result.pressure, 0.75 * target)
    check(result.pressure_piola, -0.5 * target[..., None, None] * stretch**2 * np.eye(3))
    np.testing.assert_array_equal(result.position, mesh['position'])
    np.testing.assert_array_equal(result.velocity, 0)


def test_isochoric_shear(mesh):
    mesh['position'][0, 2, 0] = 0.5
    mesh['pressure'].fill(0)
    result = fem_mixed_pressure(**mesh)
    np.testing.assert_array_equal(result.pressure, 0)
    np.testing.assert_array_equal(result.pressure_residual, 0)
    np.testing.assert_array_equal(result.pressure_piola, 0)
    expected = np.array([[2, 7, 0], [6, 2, 0], [0, 0, -1]]) / 12
    check(result.deviatoric_piola[0], mesh['shear'][:, None, None] * expected)


def test_shared_face_pressure(mesh):
    result = fem_mixed_pressure(**mesh)
    np.testing.assert_array_equal(result.pressure, mesh['pressure'] / 2)
    np.testing.assert_array_equal(result.deviatoric_piola, 0)
    check(result.nodal_force[0, 3], [0, 0, 0.5])
    check(result.nodal_force[0, 4], [0, 0, 0.25])
    check(result.nodal_force[0, :3, 2].sum(), -0.75)
    check(result.nodal_force.sum(axis=1), 0)


@pytest.mark.parametrize('height', [-0.5, 0, 1.25])
def test_pressure_work(mesh, height):
    mesh['shear'].fill(0)
    current = mesh['position'][0]
    current[3] = [0.25, -0.5, height]
    current[2, 0] = 0.5
    result = fem_mixed_pressure(**mesh)
    np.testing.assert_array_equal(result.volume_ratio, [[height, 1]])
    direction = np.array([0.25, -0.5, 0.75])
    for node in range(len(current)):
        work = 0.0
        for tet, pressure in zip(mesh['tets'], mesh['pressure'][0], strict=True):
            matrix = np.column_stack((np.ones(4), current[tet]))
            orientation = np.sign(np.linalg.det(np.column_stack((np.ones(4), mesh['reference'][tet]))))
            displaced = matrix.copy()
            displaced[tet == node, 1:] += direction
            work += pressure * orientation * (np.linalg.det(displaced) - np.linalg.det(matrix)) / 6
        check(result.nodal_force[0, node] @ direction.astype(current.dtype), work)


def assemble_one(reference, tets, current, pressure, bulk, shear, valid):
    coupling = np.zeros((current.size, len(tets)))
    elastic = np.zeros(current.size)
    local = np.zeros((len(tets), 4, 3))
    ratio = np.zeros(len(tets))
    constraint = np.zeros(len(tets))
    compliance = np.zeros(len(tets))
    for elem in np.flatnonzero(valid):
        nodes = tets[elem]
        rest = np.column_stack((np.ones(4), reference[nodes]))
        deformed = np.column_stack((np.ones(4), current[nodes]))
        volume = abs(np.linalg.det(rest)) / 6
        ratio[elem] = np.linalg.det(deformed) / np.linalg.det(rest)
        constraint[elem] = volume * (ratio[elem] - 1)
        compliance[elem] = volume / bulk[elem]
        mapping = np.linalg.solve(rest, current[nodes])[1:]
        metric = mapping @ mapping.T
        stress = shear[elem] * (metric - np.eye(3) * np.trace(metric) / 3)
        forces = -volume * np.linalg.inv(rest)[1:].T @ stress @ mapping
        volume_grad = volume * ratio[elem] * np.linalg.inv(deformed)[1:].T
        dofs = (3 * nodes[:, None] + np.arange(3)).ravel()
        coupling[dofs, elem] = volume_grad.ravel()
        elastic[dofs] += forces.ravel()
        local[elem] = forces + pressure[elem] * volume_grad
    residual = constraint + np.diag(compliance) @ pressure
    nodal = (elastic + coupling @ pressure).reshape(current.shape)
    updated = np.zeros_like(pressure)
    updated[valid] = (pressure[valid] - constraint[valid] / compliance[valid]) / 2
    return ratio, residual, local, nodal, updated


@pytest.mark.parametrize('count, rounds', [(1, 1), (7, 3), (129, 1)])
def test_mixed_equations(mesh, count, rounds):
    rng = np.random.default_rng(3701)
    dtype = mesh['reference'].dtype
    shape = (count, 5, 3)
    mesh['position'] = (mesh['reference'] + rng.uniform(-0.1, 0.1, shape)).astype(dtype)
    mesh['velocity'] = rng.uniform(-0.25, 0.25, shape).astype(dtype)
    mesh['pressure'] = rng.uniform(-2, 2, (count, 2)).astype(dtype)
    valid = rng.random((count, 2)) > 0.25
    valid[-1] = True
    fixed = rng.random(shape) < 0.2
    fixed[:, 0] = True
    fixed[:, 3] = [True, False, False]
    result = fem_mixed_pressure(**mesh, rounds=rounds, valid=valid, fixed=fixed)
    assert all(field.dtype == dtype for field in result)
    np.testing.assert_array_equal(result.position[fixed], mesh['position'][fixed])
    np.testing.assert_array_equal(result.velocity[fixed], mesh['velocity'][fixed])
    for env in range(count):
        current = mesh['position'][env].astype(float)
        velocity = mesh['velocity'][env].astype(float)
        pressure = mesh['pressure'][env].astype(float)
        free = ~fixed[env]
        for _ in range(rounds):
            ratio, residual, local, nodal, pressure = assemble_one(
                mesh['reference'], mesh['tets'], current, pressure, mesh['bulk'], mesh['shear'], valid[env],
            )
            velocity[free] += mesh['dt'] * (mesh['inv_mass'][:, None] * nodal)[free]
            current[free] += mesh['dt'] * velocity[free]
        terms = np.zeros_like(current)
        for nodes, forces in zip(mesh['tets'], local, strict=True):
            terms[nodes] += np.abs(forces)
        check(result.volume_ratio[env], ratio)
        check(result.pressure_residual[env], residual)
        check(result.element_force[env], local)
        check(result.nodal_force[env], nodal, terms)
        check(result.pressure[env], pressure)
        check(result.velocity[env], velocity)
        check(result.position[env], current)


def test_masked_slot(mesh):
    mesh['pressure'][0, 1] = np.nan
    mesh['position'][0, 4] = np.inf
    with np.errstate(all='raise'):
        result = fem_mixed_pressure(**mesh, valid=[True, False], rounds=2)
    for field in (*result[:5], result.pressure):
        np.testing.assert_array_equal(field[0, 1], 0)
        assert np.isfinite(field[0, 0]).all()
    np.testing.assert_array_equal(result.nodal_force[0, 4], 0)
    assert np.isfinite(result.position[0, :4]).all()


def test_rigid_motion(mesh):
    mesh['pressure'].fill(0)
    mesh['position'] = mesh['position'] @ np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], mesh['reference'].dtype) + 2
    result = fem_mixed_pressure(**mesh, rounds=3)
    np.testing.assert_array_equal(result.position, mesh['position'])
    for field in result[1:7]:
        np.testing.assert_array_equal(field, 0)


@pytest.mark.parametrize('key, value', [('bulk', 0), ('bulk', np.inf), ('shear', -1)])
def test_invalid_material(mesh, key, value):
    mesh[key][1] = value
    with pytest.raises(ValueError, match='bulk'):
        fem_mixed_pressure(**mesh)


def test_singular_reference(mesh):
    mesh['reference'][4, 2] = 0
    with pytest.raises(ValueError, match='reference volume'):
        fem_mixed_pressure(**mesh, valid=False)


REFERENCE = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0.25, -0.5, -1.5]], np.float32)
TETS = np.array([[0, 1, 2, 3], [0, 1, 2, 4]])
BOUND = 16 * float(np.finfo(np.float32).eps)


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def backend(request, monkeypatch, tmp_path):
    from neuron_sim.fem.material.fem_mixed_pressure import kernel as fem

    if request.param == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
        compiler = compiled_support.namespace()

        def compiled(kernel, *args):
            folder = tmp_path / str(len(list(tmp_path.iterdir())))
            folder.mkdir()
            neff, outputs = compiler['compile_trn2'](
                kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True,
            )
            counts = compiler['instruction_counts'](folder)
            assert Path(neff).stat().st_size > 0 and counts['TENSOR_TENSOR'] > 0
            assert len(outputs) == 9 and all(field.dtype == np.float32 for field in outputs)
            return outputs

        monkeypatch.setattr(fem.MixedKernel, 'simulate_batch', compiled)
    return request.param


def _frame(count):
    rng = np.random.default_rng(137)
    shape = (count, len(REFERENCE), 3)
    return dict(position=REFERENCE + rng.uniform(-0.12, 0.12, shape).astype(np.float32),
                velocity=rng.uniform(-0.3, 0.3, shape).astype(np.float32),
                pressure=rng.uniform(-2, 2, (count, 2)).astype(np.float32),
                bulk=np.array([5.5, 9.25], np.float32), shear=np.array([1.75, 2.5], np.float32),
                inv_mass=rng.uniform(0.1, 1.5, shape[:2]).astype(np.float32), dt=np.float32(0.025),
                valid=np.ones((count, 2), bool), fixed=np.zeros(shape, bool))


def _check(kernel, data, rounds):
    from neuron_sim.runtime.conv import CAPACITY

    assert 0 < kernel.sbuf_peak <= CAPACITY
    actual = kernel.run(**data)
    expected = numpy_ref(REFERENCE, TETS, **data, rounds=rounds)
    assert actual._fields == expected._fields == kernel.writes
    magnitudes = np.zeros_like(expected.nodal_force, dtype=np.float64)
    np.add.at(magnitudes, (slice(None), TETS), np.abs(expected.element_force))
    old = data['pressure'] if rounds == 1 else numpy_ref(REFERENCE, TETS, **data, rounds=rounds - 1).pressure
    volume = np.array([1, 1.5], np.float64) / 6
    terms = volume * (np.abs(expected.volume_ratio.astype(np.float64)) + 1
                      + np.abs(np.where(data['valid'], old, 0).astype(np.float64) / data['bulk']))
    for name, result, target in zip(kernel.writes, actual, expected, strict=True):
        assert result.shape == target.shape and result.dtype == target.dtype == np.float32
        for predicate in (np.isnan, np.isposinf, np.isneginf):
            np.testing.assert_array_equal(predicate(result), predicate(target))
        scale = np.abs(target.astype(np.float64)) + 1
        if name == 'nodal_force':
            scale = rounds * (magnitudes + 1)
        elif name == 'pressure_residual':
            scale = rounds * (terms + 1)
        finite = np.isfinite(target)
        error = np.zeros_like(scale)
        error[finite] = np.abs(result[finite].astype(np.float64) - target[finite]) / (BOUND * scale[finite])
        location = tuple(map(int, np.unravel_index(error.argmax(), error.shape)))
        assert error.max() <= 1, (name, location, result[location], target[location], error.max())
    for field in (*actual[:5], actual.pressure):
        np.testing.assert_array_equal(field[~data['valid']], 0)
    for name in ('position', 'velocity'):
        fixed = data['fixed']
        if fixed.ndim < 3:
            fixed = np.broadcast_to(fixed[..., None], data[name].shape)
        np.testing.assert_array_equal(getattr(actual, name)[fixed].view(np.uint32), data[name][fixed].view(np.uint32))
    return actual


@pytest.mark.simulator
@pytest.mark.parametrize('case,count,rounds', [
    ('rest', 1, 1), ('unequal', 1, 1), ('shear', 7, 1), ('shared', 7, 3), ('fixed', 7, 2),
    ('disabled', 7, 2), ('flattened', 1, 1), ('inverted', 7, 1), ('tail', 129, 2),
    ('inactive_node', 7, 2), ('supports', 7, 2),
])
def test_assembly(backend, case, count, rounds):
    from neuron_sim.fem.material.fem_mixed_pressure import kernel as fem

    data = _frame(count)
    if case in ('rest', 'unequal', 'shear'):
        data['position'][:] = REFERENCE
        data['velocity'].fill(0)
        data['pressure'].fill(0)
    if case == 'unequal':
        data['pressure'][0] = [2, -1]
    elif case == 'shear':
        data['position'][..., 0] += 0.5 * REFERENCE[:, 1]
    elif case == 'fixed':
        data['fixed'][:, 0] = True
        data['fixed'][::2, 1, 2] = True
        data['inv_mass'][:, 3] = 0
    elif case == 'supports':
        data['fixed'] = np.array([True, False, True, False, False])
        data['velocity'][:, 0, 0] = -0.
    elif case == 'inactive_node':
        data['valid'][:, 1] = False
        data['position'][:, 4] = np.inf
        data['pressure'][:, 1] = np.nan
    elif case in ('disabled', 'tail'):
        data['valid'][::3, 0] = False
        data['valid'][1::3, 1] = False
        data['valid'][0] = False
        data['pressure'][~data['valid']] = np.nan
    elif case == 'flattened':
        data['position'][0, 3] = data['position'][0, 0]
    elif case == 'inverted':
        data['position'][..., 2] *= -1
    result = _check(fem.build(REFERENCE, TETS, rounds), data, rounds)
    if case == 'rest':
        np.testing.assert_array_equal(result.nodal_force, 0)
    elif case == 'unequal':
        np.testing.assert_array_equal(result.pressure_piola[0, :, 0, 0], [-2, 1])
    elif case == 'shear':
        np.testing.assert_array_equal(result.volume_ratio, 1)
        np.testing.assert_array_equal(result.pressure_residual, 0)
        assert np.any(result.deviatoric_piola)
    elif case == 'inactive_node':
        np.testing.assert_array_equal(result.nodal_force[:, 4], 0)
        assert np.isfinite(result.position[:, :4]).all()
    elif case == 'fixed':
        assert np.any(result.nodal_force[data['fixed']])
    elif case == 'flattened':
        assert result.volume_ratio[0, 0] == 0 and np.any(result.pressure_piola[0, 0])
    elif case == 'inverted':
        assert np.all(result.volume_ratio < 0)


@pytest.mark.simulator
@pytest.mark.parametrize('change,field', [('pressure', 'pressure_piola'), ('position', 'volume_ratio'),
                                          ('valid', 'element_force'), ('bulk', 'pressure'),
                                          ('shear', 'deviatoric_piola')])
def test_reuse(backend, change, field):
    from neuron_sim.fem.material.fem_mixed_pressure import kernel as fem

    kernel = fem.build(REFERENCE, TETS, rounds=2)
    data = _frame(129 if change == 'pressure' else 7)
    before = _check(kernel, data, 2)
    if change in ('bulk', 'shear'):
        data[change][0] *= 2
    elif change == 'position':
        data[change][-1, 3, 2] += 0.25
    elif change == 'valid':
        data[change][-1, 0] = False
    else:
        data[change][-1, 0] += 1
    after = _check(kernel, data, 2)
    assert np.any(getattr(before, field)[-1, 0] != getattr(after, field)[-1, 0])
    if change not in ('bulk', 'shear'):
        for first, second in zip(before, after, strict=True):
            np.testing.assert_array_equal(first[:-1], second[:-1], strict=True)
