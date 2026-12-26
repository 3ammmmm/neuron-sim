"""Analytic spatial fields and independent material-coordinate heat balances, then a comparison of both NKI
execution levels with the float32 tetrahedral heat balance.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.fem.thermal.fem_aniso_conduction.reference import fem_aniso_conduction
from neuron_sim.fem.thermal.fem_aniso_conduction.reference import fem_aniso_conduction as numpy_ref
from tests.support import compiled

_UNIT = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
_TET = np.array([[0, 1, 2, 3]])
_AXES = [[.6, -.8, 0], [.8, .6, 0], [0, 0, 1]]


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_check(actual, expected, scale=None, *, dtype=None):
    expected = np.asarray(expected, np.float64)
    assert actual.shape == expected.shape
    bound = 16 * np.finfo(dtype or actual.dtype).eps * (1 + (abs(expected) if scale is None else scale))
    ratio = abs(actual.astype(np.float64) - expected) / bound
    assert ratio.max() <= 1, ratio.max()


def test_rotated_axes_linear_field(dtype):
    reference = np.array(_UNIT, dtype)
    temperature = np.array([[10, 12, 11, 9]], dtype)
    result = fem_aniso_conduction(reference, _TET, reference[None], _AXES, [6, 1, 3], 10, temperature, .6)
    _reference_check(result.reference_tensor[0, 0], [[2.8, 2.4, 0], [2.4, 4.2, 0], [0, 0, 3]])
    _reference_check(result.temperature_gradient[0, 0], [2, 1, -1])
    _reference_check(result.heat_flux[0, 0], [-8, -9, 3])
    _reference_check(result.element_heat[0, 0], [1.4, -.8, -.9, .3])
    _reference_check(result.temperature, [[10.14, 11.92, 10.91, 9.03]])


@pytest.mark.parametrize('axes', [np.eye(3), _AXES])
def test_isotropic_rigid_motion(dtype, axes):
    reference = np.array(_UNIT, dtype)
    current = reference @ np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], dtype) + 5
    temperature = np.array([[4, 7, 6, 3]], dtype)
    result = fem_aniso_conduction(reference, _TET, current[None], axes, [2, 2, 2], 1, temperature, .3)
    _reference_check(result.current_tensor[0, 0], 2 * np.eye(3))
    _reference_check(result.temperature_gradient[0, 0], [-2, 3, -1])
    _reference_check(result.heat_flux[0, 0], [4, -6, 2])
    _reference_check(result.nodal_heat, [[.4, -.3, -.2, .1]])


def test_material_follows_rotation(dtype):
    reference = np.array(_UNIT, dtype)
    current = reference @ np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype)
    temperature = np.array([[0, 2, -3, 1]], dtype)
    result = fem_aniso_conduction(reference, _TET, current[None], np.eye(3), [2, 5, 7], 1, temperature, .3)
    _reference_check(result.current_tensor[0, 0], np.diag([7, 2, 5]))
    _reference_check(result.heat_flux[0, 0], [-7, -4, 15])
    _reference_check(result.nodal_heat, [[-.2, -.2, .75, -.35]])


def test_volume_changing_shear(dtype):
    reference = np.array(_UNIT, dtype)
    current = np.array([[[0, 0, 0], [2, 0, 0], [1, 1, 0], [0, 0, 1]]], dtype)
    temperature = np.array([[1, 3, 4, 0]], dtype)
    result = fem_aniso_conduction(reference, _TET, current, np.eye(3), [2, 4, 6], 2, temperature, .3)
    _reference_check(result.current_tensor[0, 0], [[6, 2, 0], [2, 2, 0], [0, 0, 3]])
    _reference_check(result.temperature_gradient[0, 0], [1, 2, -1])
    _reference_check(result.heat_flux[0, 0], [-10, -6, 3])
    _reference_check(result.nodal_heat, [[.5, -.2, -.6, .3]])


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_shared_materials(dtype, nenv):
    reference = np.array([[0, 0, 0], [2, 0, 0], [.5, 1, 0], [0, 0, 1], [0, .5, -2]], dtype)
    tets = np.array([[2, 0, 3, 1], [4, 2, 1, 0]])
    rng = np.random.default_rng(36036)
    current = np.tile(reference, (nenv, 1, 1))
    current[..., 0] += rng.integers(-3, 4, (nenv, 1)) * reference[:, 1] / 8
    state = rng.uniform(-1, 1, (nenv, 5)).astype(dtype)
    capacity = rng.uniform(1, 4, state.shape).astype(dtype)
    dt = rng.uniform(.01, .1, nenv).astype(dtype)
    axes = np.array([_AXES, np.eye(3)], dtype)
    coefficients = rng.uniform(.5, 3, (nenv, 2, 3)).astype(dtype)
    fixed = np.zeros_like(state, bool)
    fixed[1::2, 2] = True
    result = fem_aniso_conduction(reference, tets, current, axes, coefficients, capacity, state, dt, fixed=fixed)
    assert all(value.dtype == dtype for value in result[1:])
    np.testing.assert_array_equal(result.invalid_tets, np.zeros((nenv, 2), bool))
    initial = state.astype(np.float64)
    heat = np.zeros_like(initial)
    scale = np.zeros_like(initial)
    for index, nodes in enumerate(tets):
        affine = np.column_stack((np.ones(4), reference[nodes]))
        volume = abs(np.linalg.det(affine)) / 6
        derivatives = np.linalg.inv(affine)[1:]
        principal = axes[index].astype(np.float64).T @ derivatives
        stiffness = principal.T @ (coefficients[:, index, :, None] * principal)
        local = -volume * dt[:, None] * np.einsum('bij,bj->bi', stiffness, initial[:, nodes])
        _reference_check(result.element_heat[:, index], local)
        heat[:, nodes] += local
        scale[:, nodes] += abs(local)
        spatial = np.concatenate((np.ones((nenv, 4, 1)), current[:, nodes]), axis=2)
        gradient = np.linalg.solve(spatial, initial[:, nodes, None])[:, 1:, 0]
        _reference_check(result.temperature_gradient[:, index], gradient)
        mapped_axes = (derivatives @ current[:, nodes]).swapaxes(-1, -2) @ axes[index]
        projection = np.einsum('bji,bj->bi', mapped_axes, gradient)
        flux = -np.einsum('bij,bj->bi', mapped_axes, coefficients[:, index] * projection)
        _reference_check(result.heat_flux[:, index], flux)
    _reference_check(result.nodal_heat, heat, scale)
    reaction = np.where(fixed, -heat, 0)
    _reference_check(result.fixed_heat, reaction, scale)
    np.testing.assert_array_equal(result.temperature[fixed], initial[fixed])
    expected = initial + (heat + reaction) / capacity
    _reference_check(result.temperature, expected)
    final_energy = result.temperature.astype(np.float64) * capacity
    initial_energy = initial * capacity
    _reference_check(final_energy.sum(1) - initial_energy.sum(1), reaction.sum(1),
                     (abs(initial_energy) + abs(expected * capacity) + abs(reaction)).sum(1), dtype=dtype)


def test_zero_capacity_and_thermostat(dtype):
    reference = np.array(_UNIT, dtype)
    state = np.array([[1, 4, 3, 2]], dtype)
    with np.errstate(all='raise'):
        result = fem_aniso_conduction(reference, _TET, reference[None], np.eye(3), [2, 3, 6],
                                      [0, 0, 2, 3], state, 1, fixed=[False, True, False, True])
    np.testing.assert_array_equal(result.nodal_heat, [[3, -1, -1, -1]])
    np.testing.assert_array_equal(result.fixed_heat, [[0, 1, 0, 1]])
    np.testing.assert_array_equal(result.temperature, [[1, 4, 2.5, 2]])


def test_degenerate_and_inverted(dtype):
    reference = np.array([*_UNIT, [1, 1, 0]], dtype)
    tets = np.array([[0, 1, 2, 3], [0, 1, 2, 4], [1, 1, 2, 3]])
    current = np.tile(reference, (3, 1, 1))
    current[:, 3, 2] = [1, 0, -1]
    current[:, 4, 2] = 1
    state = np.tile(np.arange(5, dtype=dtype), (3, 1))
    with np.errstate(all='raise'):
        result = fem_aniso_conduction(reference, tets, current, np.eye(3), 1, 1, state, .5)
    invalid = np.ones((3, 3), bool)
    invalid[0, 0] = False
    np.testing.assert_array_equal(result.invalid_tets, invalid)
    for field in result[1:6]:
        np.testing.assert_array_equal(field[invalid], 0)
    np.testing.assert_array_equal(result.temperature[1:], state[1:])
    np.testing.assert_array_equal(result.temperature[:, 4], state[:, 4])
    _reference_check(result.heat_flux[0, 0], [-1, -2, -3])


@pytest.mark.parametrize('mode', ['uniform', 'zero_dt', 'insulator', 'empty'])
def test_no_change(dtype, mode):
    reference = np.array(_UNIT, dtype)
    state = np.array([[1, 2, 3, 4]], dtype)
    if mode == 'uniform':
        state.fill(7)
    tets = _TET[:0] if mode == 'empty' else _TET
    result = fem_aniso_conduction(reference, tets, reference[None], _AXES, 0 if mode == 'insulator' else 1,
                                  1, state, 0 if mode == 'zero_dt' else 1)
    np.testing.assert_array_equal(result.temperature, state)
    np.testing.assert_array_equal(result.nodal_heat, 0)
    if mode == 'zero_dt':
        _reference_check(result.heat_flux[0, 0], [-1, -2, -3])
    else:
        np.testing.assert_array_equal(result.heat_flux, 0)


@pytest.mark.parametrize('axes', [np.zeros((3, 3)), np.ones((3, 3)), np.diag([1, 2, 1]),
                                  np.diag([1, np.nan, 1]), [[1, .6, 0], [0, .8, 0], [0, 0, 1]]])
def test_invalid_axes(dtype, axes):
    reference = np.array(_UNIT, dtype)
    with pytest.raises(ValueError, match='orthonormal|finite'):
        fem_aniso_conduction(reference, _TET, reference[None], axes, 1, 1, np.ones((1, 4), dtype), 1)


REST = np.array([[0, 0, 0], [1, 0, 0], [.25, 1, 0], [0, .25, 1], [0, 0, -1.5], [1, 1, 0]], np.float32)
TETS = np.array([[3, 0, 1, 2], [1, 0, 4, 2], [0, 1, 2, 5]], np.int32)
CASES = [('rotation', 1), ('isotropic', 7), ('shared', 7), ('fixed', 7), ('invalid', 7),
         ('inactive', 7), ('switch', 7), ('tail', 129)]


def _frame(case, nenv):
    rng = np.random.default_rng(136)
    current = np.tile(REST, (nenv, 1, 1))
    angle = rng.uniform(-2, 2, (nenv, len(TETS))).astype(np.float32)
    axes = np.broadcast_to(np.eye(3, dtype=np.float32), (*angle.shape, 3, 3)).copy()
    axes[..., 0, 0] = axes[..., 1, 1] = np.cos(angle)
    axes[..., 1, 0] = np.sin(angle)
    axes[..., 0, 1] = -np.sin(angle)
    conductivity = rng.uniform(.1, 2., (*angle.shape, 3)).astype(np.float32)
    temperature = rng.uniform(-1, 1, current.shape[:2]).astype(np.float32)
    capacity = rng.uniform(.5, 3, temperature.shape).astype(np.float32)
    fixed = np.zeros_like(temperature, bool)
    dt = rng.uniform(.01, .2, nenv).astype(np.float32)
    if case in ('rotation', 'isotropic'):
        current = current @ np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], np.float32)
        if case == 'isotropic':
            conductivity.fill(1.25)
    if case in ('shared', 'switch', 'tail'):
        current[..., 0] += .375 * current[..., 1]
        current[:, 3, 2] = rng.uniform(.75, 1.5, nenv)
        current[:, 4, 0] += .125
    if case in ('fixed', 'tail'):
        fixed[:, 0] = True
        fixed[::2, 3] = True
        capacity[:, 1] = 0
        temperature[:, 1] = -0.
    if case in ('invalid', 'tail'):
        current[::3, 3] = current[::3, 1]
        current[1::3, 4, 2] *= -1
        current[:, 5, 2] = 1.
    if case == 'inactive':
        dt[::3] = 0
        temperature[1::3] = -0.
        conductivity[2::3] = 0
    return dict(current=current, axes=axes, conductivity=conductivity, nodal_capacity=capacity,
                temperature=temperature, dt=dt, fixed=fixed)


def _compiled(program, frame, folder, expected):
    from neuron_sim.fem.thermal.fem_aniso_conduction import kernel as fem

    compiler = compiled.namespace()['compile_trn2']
    data = program.inputs(**frame)
    chunks = []
    for index, inputs in enumerate(program.batches(data)):
        artifacts = folder / str(index)
        artifacts.mkdir(parents=True)
        neff, physical = compiler(program.function, *inputs, artifacts_dir=str(artifacts), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert physical[0].dtype == np.int32
        assert np.isin(physical[0], [0, 1]).all()
        chunks.append(physical)
    fields = []
    for parts, reference in zip(zip(*chunks, strict=True), expected, strict=True):
        values = np.concatenate(parts).reshape(-1, *reference.shape[1:])[:data.nenv]
        fields.append(values.astype(bool) if reference.dtype == bool else values)
    return fem.FemAnisoConduction(*fields)


def _kernel_check(actual, expected, frame):
    np.testing.assert_array_equal(actual.invalid_tets, expected.invalid_tets, strict=True)
    inactive = frame['fixed'] | (frame['nodal_capacity'] == 0) | (expected.nodal_heat == 0)
    np.testing.assert_array_equal(actual.temperature[inactive].view(np.uint32),
                                  frame['temperature'][inactive].view(np.uint32))
    np.testing.assert_array_equal(actual.fixed_heat[~frame['fixed']].view(np.uint32), 0)
    np.testing.assert_array_equal(actual.fixed_heat[frame['fixed']], -actual.nodal_heat[frame['fixed']])
    for field in actual[1:6]:
        np.testing.assert_array_equal(field[expected.invalid_tets], 0.)
    incident = np.zeros_like(expected.nodal_heat, np.float64)
    for tet, corners in enumerate(TETS):
        incident[:, corners] += abs(expected.element_heat[:, tet].astype(np.float64))
    for name, value, target in zip(expected._fields[1:], actual[1:], expected[1:], strict=True):
        assert value.dtype == target.dtype == np.float32 and value.shape == target.shape
        assert np.isfinite(value).all()
        error = abs(value.astype(np.float64) - target)
        scale = incident if name in ('nodal_heat', 'fixed_heat') else abs(target.astype(np.float64))
        ratio = error / (16 * np.finfo(np.float32).eps * (scale + 1))
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, worst, value[worst], target[worst])


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,nenv', CASES)
def test_conduction(level, case, nenv, tmp_path, monkeypatch):
    from neuron_sim.fem.thermal.fem_aniso_conduction import kernel as fem
    from tests.support.kernel_contract_checks import simulator_only

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    program = fem.build(REST, TETS)
    frame = _frame(case, nenv)
    previous = None
    for step in range(2 if case == 'switch' else 1):
        if step:
            frame['axes'] = frame['axes'].swapaxes(-1, -2)[..., [2, 0, 1], :]
            frame['conductivity'] = frame['conductivity'][..., ::-1] * .5
        expected = numpy_ref(REST, TETS, **frame)
        if level == 'nki':
            with simulator_only():
                actual = program.run(**frame)
        else:
            actual = _compiled(program, frame, tmp_path / str(step), expected)
        _kernel_check(actual, expected, frame)
        if case == 'inactive':
            np.testing.assert_array_equal(actual.nodal_heat, 0.)
        if case == 'switch':
            if step:
                assert not np.array_equal(actual.heat_flux, previous)
            previous = actual.heat_flux


@pytest.mark.simulator
def test_nki_closed_form():
    from neuron_sim.fem.thermal.fem_aniso_conduction import kernel as fem
    from tests.support.kernel_contract_checks import simulator_only

    reference = np.eye(4, 3, k=-1, dtype=np.float32)
    temperature = np.array([[0, 1, 2, 3]], np.float32)
    with simulator_only():
        result = fem.fem_aniso_conduction(reference, np.array([[2, 0, 3, 1]]), reference[None],
                                          np.eye(3), [1, 2, 3], 2, temperature, 6.,
                                          fixed=[True, False, False, False], G=2)
    np.testing.assert_array_equal(result.heat_flux, [[[-1, -4, -9]]])
    np.testing.assert_array_equal(result.element_heat, [[[-4, 14, -9, -1]]])
    np.testing.assert_array_equal(result.fixed_heat, [[-14, 0, 0, 0]])
    np.testing.assert_array_equal(result.temperature, [[0, .5, 0, -1.5]])


@pytest.mark.simulator
def test_nki_rejects_lost_shared_heat(monkeypatch):
    from neuron_sim.fem.thermal.fem_aniso_conduction import kernel as fem
    from neuron_sim.runtime.conv import scatter_static
    from tests.support.kernel_contract_checks import simulator_only

    frame = _frame('shared', 7)
    expected = numpy_ref(REST, TETS, **frame)
    monkeypatch.setattr(fem, 'scatter_add_static', scatter_static)
    with simulator_only():
        wrong = fem.build(REST, TETS).run(**frame)
    with pytest.raises(AssertionError, match='nodal_heat'):
        _kernel_check(wrong, expected, frame)
