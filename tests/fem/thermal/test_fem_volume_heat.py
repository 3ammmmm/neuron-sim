"""Analytic moments, independent quadrature and energy checks for volume heat.

Compare both physical execution paths with the volume heat and conduction references.
"""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.fem.thermal.fem_volume_heat.static import BINDING
from neuron_sim.fem.thermal.fem_volume_heat import reference as volume_module
from neuron_sim.fem.thermal.fem_volume_heat.reference import fem_volume_conduction, fem_volume_heat
from neuron_sim.fem.thermal.fem_volume_heat.reference import fem_volume_conduction as conduction
from neuron_sim.fem.thermal.fem_volume_heat.reference import fem_volume_heat as numpy_ref
from tests.support import compiled as compiled_support

_TET = np.array([[0, 1, 2, 3]])
_PAIR = np.array([[3, 1, 0, 2], [2, 4, 0, 1]])
_INSULATED = np.empty((0, 3), dtype=int)


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_check(actual, expected, scale=None):
    expected = np.asarray(expected, float)
    assert actual.shape == expected.shape
    bound = 16 * np.finfo(actual.dtype).eps * (1 + (abs(expected) if scale is None else scale))
    ratio = abs(actual.astype(float) - expected) / bound
    assert ratio.max() <= 1, ratio.max()


def _unit(dtype):
    return np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 3]], dtype)


@pytest.mark.parametrize('corner', range(4))
def test_shape_moments(dtype, corner):
    reference = _unit(dtype)
    state = np.array([[1, 2, 3, 4]], dtype)
    basis = np.eye(4, dtype=dtype)[corner]
    result = fem_volume_heat(reference, _TET, reference[None], 8, state, 2, corner_source=20 * basis)
    expected = 1 + basis[None]
    np.testing.assert_array_equal(result.element_power, expected[:, None])
    np.testing.assert_array_equal(result.nodal_capacity, [[2] * 4])
    np.testing.assert_array_equal(result.nodal_heat, 2 * expected)
    np.testing.assert_array_equal(result.delta_temperature, expected)
    np.testing.assert_array_equal(result.temperature, state + expected)
    np.testing.assert_array_equal(result.input_heat, [10])


@pytest.mark.parametrize('volume', ['reference', 'current'])
def test_constant_under_deformation(dtype, volume):
    reference = _unit(dtype)
    current = np.tile(reference, (4, 1, 1))
    current[:, 3, 2] = [3, 6, -9, 0]
    state = np.full((4, 4), 10, dtype)
    result = fem_volume_heat(reference, _TET, current, 4, state, .5, source=-8, volume=volume)
    np.testing.assert_array_equal(result.reference_volume, [1])
    np.testing.assert_array_equal(result.current_volume, [[1], [2], [3], [0]])
    factors = [1, 2, 3, 0] if volume == 'current' else [1] * 4
    expected = -np.repeat(np.array(factors)[:, None], 4, axis=1)
    np.testing.assert_array_equal(result.nodal_capacity, np.ones_like(state))
    np.testing.assert_array_equal(result.element_power, 2 * expected[:, None])
    np.testing.assert_array_equal(result.delta_temperature, expected)
    np.testing.assert_array_equal(result.temperature, state + expected)


def test_shared_thermostat_and_history(dtype):
    reference = np.vstack((_unit(dtype), np.array([0, 0, -6], dtype)))
    state = np.full((1, 5), 20, dtype)
    first = fem_volume_heat(reference, _PAIR, reference[None], [4, 6], state, 2,
                            source=[16, -4], fixed=[True, False, False, False, True])
    np.testing.assert_array_equal(first.nodal_capacity, [[4, 4, 4, 1, 3]])
    np.testing.assert_array_equal(first.nodal_heat, [[4, 4, 4, 8, -4]])
    np.testing.assert_array_equal(first.fixed_heat, [[-4, 0, 0, 0, 4]])
    np.testing.assert_array_equal(first.temperature, [[20, 21, 21, 28, 20]])
    np.testing.assert_array_equal(first.cumulative_heat, [16])
    second = fem_volume_heat(reference, _PAIR, reference[None], [4, 6], first.temperature, .5,
                             source=-4, fixed=True, cumulative_heat=first.cumulative_heat)
    np.testing.assert_array_equal(second.temperature, first.temperature)
    np.testing.assert_array_equal(second.fixed_heat, [[1.5, 1.5, 1.5, .5, 1]])
    np.testing.assert_array_equal(second.input_heat, [-6])
    np.testing.assert_array_equal(second.cumulative_heat, [10])


@pytest.mark.parametrize('source,dt', [(0, 1), (7, 0)])
def test_no_response(dtype, source, dt):
    reference = _unit(dtype)
    state = np.array([[-0., 2, 3, 4]], dtype)
    result = fem_volume_heat(reference, _TET, reference[None], 3, state, dt, source=source, cumulative_heat=9)
    assert result.temperature.tobytes() == state.tobytes()
    np.testing.assert_array_equal(result.delta_temperature, 0)
    np.testing.assert_array_equal(result.nodal_heat, 0)
    np.testing.assert_array_equal(result.cumulative_heat, [9])
    np.testing.assert_array_equal(result.element_power, source / 4)


def _volumes(vertices):
    homogeneous = np.ones((*vertices.shape[:-1], 4))
    homogeneous[..., :3] = vertices
    return abs(np.linalg.det(homogeneous)) / 6


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('volume', ['reference', 'current'])
def test_quadrature_and_energy(dtype, nenv, volume):
    rng = np.random.default_rng(40040)
    reference = np.array([[0, 0, 0], [2, .5, 0], [0, 1, .25], [.5, 0, 1], [0, .25, -2], [3, 3, 3]], dtype)
    current = (reference + rng.uniform(-.15, .15, (nenv, 6, 3))).astype(dtype)
    state = rng.uniform(1, 5, (nenv, 6)).astype(dtype)
    capacity = rng.uniform(1, 6, (nenv, 2)).astype(dtype)
    constant = rng.uniform(-2, 2, (nenv, 2)).astype(dtype)
    corners = rng.uniform(-5, 5, (nenv, 2, 4)).astype(dtype)
    fixed = rng.random(state.shape) < .3
    dt = rng.uniform(.01, .5, nenv).astype(dtype)
    history = rng.uniform(-1, 1, nenv).astype(dtype)
    result = fem_volume_heat(reference, _PAIR, current, capacity, state, dt, source=constant,
                             corner_source=corners, fixed=fixed, volume=volume, cumulative_heat=history)
    assert all(array.dtype == dtype for array in result)
    initial = _volumes(reference[_PAIR])
    deformed = _volumes(current[:, _PAIR])
    measure = initial if volume == 'reference' else deformed
    _reference_check(result.reference_volume, initial)
    _reference_check(result.current_volume, deformed)

    points = np.vstack((np.eye(4), np.full(4, .25)))
    weights = np.array([.05, .05, .05, .05, .8])
    density = constant.astype(float)[..., None] + corners.astype(float)
    local = ((density @ points.T * weights) @ points) * measure[..., None]
    _reference_check(result.element_power, local)
    storage = np.zeros(state.shape)
    heat = np.zeros(state.shape)
    scale = np.zeros(state.shape)
    for index, nodes in enumerate(_PAIR):
        storage[:, nodes] += capacity[:, index, None].astype(float) * initial[index] / 4
        contribution = local[:, index] * dt[:, None]
        heat[:, nodes] += contribution
        scale[:, nodes] += abs(contribution)
    _reference_check(result.nodal_capacity, storage)
    _reference_check(result.nodal_heat, heat, scale)
    reaction = np.where(fixed, -heat, 0)
    _reference_check(result.fixed_heat, reaction)
    delta = np.divide(heat + reaction, storage, out=np.zeros_like(storage), where=storage > 0)
    _reference_check(result.delta_temperature, delta)
    _reference_check(result.temperature, state + delta)
    unchanged = fixed | (storage == 0)
    assert result.temperature[unchanged].tobytes() == state[unchanged].tobytes()
    np.testing.assert_array_equal(result.delta_temperature[unchanged], 0)
    np.testing.assert_array_equal(result.fixed_heat[~fixed], 0)
    np.testing.assert_array_equal(result.nodal_capacity[:, -1], 0)
    np.testing.assert_array_equal(result.nodal_heat[:, -1], 0)

    supplied = density.mean(axis=2) * measure * dt[:, None]
    total = supplied.sum(axis=1)
    _reference_check(result.input_heat, total, abs(supplied).sum(axis=1))
    _reference_check(result.cumulative_heat, history + total, abs(history) + abs(total))
    stored = (storage * result.delta_temperature).sum(axis=1)
    balance = stored - result.fixed_heat.astype(float).sum(axis=1)
    _reference_check(balance.astype(dtype), total, abs(heat + reaction).sum(axis=1) + abs(reaction).sum(axis=1))


@pytest.mark.parametrize('options', [dict(volume='signed'), dict(source=np.inf), dict(corner_source=np.nan),
                                     dict(dt=-1), dict(heat_capacity=0)])
def test_invalid_inputs(dtype, options):
    reference = _unit(dtype)
    parameters = dict(heat_capacity=1, dt=1, temperature=np.zeros((1, 4), dtype))
    with pytest.raises(ValueError):
        fem_volume_heat(reference, _TET, reference[None], **(parameters | options))


def test_conduction_binding():
    import inspect

    assert volume_module.BINDING is BINDING
    assert BINDING.segment == fem_volume_conduction.__name__
    assert BINDING.reads == tuple(inspect.signature(fem_volume_conduction).parameters)[3:]
    assert BINDING.writes == volume_module.FemVolumeConduction._fields


@pytest.mark.parametrize('slope', [(0, 0, 0), (2, -4, 3), (-1, 0, 0)])
@pytest.mark.parametrize('order', [[0, 1, 2, 3], [3, 2, 0, 1]])
def test_linear_flux(dtype, slope, order):
    reference = _unit(dtype)
    state = (reference @ np.array(slope, dtype) + 9)[None]
    current = np.zeros_like(reference[None])
    result = fem_volume_conduction(reference, np.array([order]), _INSULATED, current, state, 2, 6, .5)
    gradient = np.array([[slope]], float)
    _reference_check(result.gradient, gradient)
    _reference_check(result.flux, -6 * gradient)
    other = -3 * np.array(slope) / [1, 2, 3]
    expected = np.r_[-other.sum(), other][None]
    _reference_check(result.conducted_heat, expected)
    _reference_check(result.temperature, state + expected / 2)
    np.testing.assert_array_equal(result.surface_heat, 0)
    if not any(slope):
        assert result.temperature.tobytes() == state.tobytes()


@pytest.mark.parametrize('fixed', [[True, False, False, False], [True, True, False, True], [True] * 4])
def test_fixed_balance(dtype, fixed):
    reference = _unit(dtype)
    state = np.array([[-0., 4, 2, 3]], dtype)
    capacity = np.where(fixed, 0, [1, 2, 4, 8])
    result = fem_volume_conduction(reference, _TET, np.array([[0, 1, 2]]), reference[None], state,
                                   capacity, 6, 1, fixed=fixed, coefficient=12, ambient=5)
    conducted = np.array([[29, -24, -3, -2]])
    surface = np.array([[14, 10, 12, 0]])
    net = conducted + surface
    _reference_check(result.conducted_heat, conducted)
    _reference_check(result.surface_heat, surface)
    _reference_check(result.nodal_heat, net)
    _reference_check(result.fixed_heat, np.where(fixed, -net, 0))
    assert result.temperature[:, fixed].tobytes() == state[:, fixed].tobytes()
    stored = (result.temperature - state) * capacity.astype(dtype)
    _reference_check(stored, np.where(fixed, 0, net))
    _reference_check((stored - result.fixed_heat).sum(axis=1), surface.sum(axis=1))


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('exchange', [False, True])
def test_shared_integrals(dtype, nenv, exchange):
    rng = np.random.default_rng(600)
    reference = np.array([[0, 0, 0], [2, .5, 0], [0, 1, .25], [.5, 0, 1], [0, .25, -2], [3, 3, 3]], dtype)
    faces = np.array([[3, 1, 0], [4, 0, 2]])
    current = (reference + rng.uniform(-.2, .2, (nenv, 6, 3))).astype(dtype)
    state = rng.uniform(-2, 3, (nenv, 6)).astype(dtype)
    capacity = rng.uniform(1, 5, state.shape).astype(dtype)
    conductivity = rng.uniform(.1, 2, (nenv, 2)).astype(dtype)
    ambient = rng.uniform(0, 5, (nenv, 2)).astype(dtype)
    dt = rng.uniform(.1, .5, nenv).astype(dtype)
    fixed = rng.random(state.shape) < .3
    active = rng.random((nenv, 2)) > .25
    active[0] = True
    insulated = rng.random(active.shape) < .2 if exchange else np.ones_like(active)
    result = fem_volume_conduction(reference, _PAIR, faces, current, state, capacity, conductivity, dt,
                                   active, fixed, ambient, [2, 3], insulated)
    assert all(field.dtype == dtype for field in result)
    conducted = np.zeros(state.shape)
    scale = np.zeros(state.shape)
    surface = np.zeros(state.shape)
    midpoints = (1 - np.eye(3)) / 2
    for index, nodes in enumerate(_PAIR):
        matrix = np.column_stack((np.ones(4), reference[nodes]))
        basis = np.linalg.solve(matrix, np.eye(4))[1:]
        gradient = (state[:, nodes] @ basis.T) * active[:, index, None]
        flux = -conductivity[:, index, None] * gradient
        _reference_check(result.gradient[:, index], gradient)
        _reference_check(result.flux[:, index], flux)
        local = (flux @ basis) * (abs(np.linalg.det(matrix)) / 6) * dt[:, None]
        conducted[:, nodes] += local
        scale[:, nodes] += abs(local)
        face = faces[index]
        first, second, third = current[:, face].astype(float).transpose(1, 0, 2)
        area = np.linalg.norm(np.cross(second - first, third - first), axis=1) / 2
        delta = ambient[:, index, None] - state[:, face] @ midpoints
        weight = area * (2 + index) * dt * active[:, index] * ~insulated[:, index] / 3
        surface[:, face] += (delta @ midpoints.T) * weight[:, None]
    _reference_check(result.conducted_heat, conducted, scale)
    _reference_check(result.conducted_heat.sum(axis=1), np.zeros(nenv), scale.sum(axis=1))
    _reference_check(result.surface_heat, surface)
    net = conducted + surface
    reaction = np.where(fixed, -net, 0)
    _reference_check(result.nodal_heat, net, scale + abs(surface))
    _reference_check(result.fixed_heat, reaction, scale + abs(surface))
    _reference_check(result.temperature, state + (net + reaction) / capacity)
    stored = (result.temperature.astype(float) - state) * capacity
    _reference_check(stored.astype(dtype), net + reaction,
                     scale + abs(surface) + 2 * abs(state.astype(float)) * capacity)
    unchanged = fixed | (net == 0)
    assert result.temperature[unchanged].tobytes() == state[unchanged].tobytes()
    np.testing.assert_array_equal(result.flux[~active], 0)
    np.testing.assert_array_equal(result.fixed_heat[~fixed], 0)


@pytest.mark.parametrize('mode', ['inactive', 'flat', 'repeated', 'zero_dt', 'zero_k'])
def test_conduction_no_response(dtype, mode):
    reference = _unit(dtype)
    state = np.array([[-0., 4, 3, 2]], dtype)
    if mode == 'flat':
        reference[3] = [1, 1, 0]
    tets = np.array([[0, 1, 2, 2]]) if mode == 'repeated' else _TET
    result = fem_volume_conduction(reference, tets, _INSULATED, reference[None], state, 1,
                                   0 if mode == 'zero_k' else 2, 0 if mode == 'zero_dt' else 1,
                                   active=mode != 'inactive')
    assert result.temperature.tobytes() == state.tobytes()
    np.testing.assert_array_equal(result.nodal_heat, 0)
    if mode != 'zero_dt':
        np.testing.assert_array_equal(result.flux, 0)
    if mode in ('inactive', 'flat', 'repeated'):
        np.testing.assert_array_equal(result.gradient, 0)


@pytest.mark.parametrize('faces', [[[0, 1, 2]], [[0, 1, 3], [3, 1, 0]]])
def test_reject_shared_or_duplicate_face(dtype, faces):
    reference = np.vstack((_unit(dtype), np.array([0, 0, -1], dtype)))
    with pytest.raises(ValueError, match='exterior|duplicate'):
        fem_volume_conduction(reference, _PAIR, np.array(faces), reference[None], np.ones((1, 5), dtype), 1, 1, 1)


REFERENCE = np.array([[0, 0, 0], [2, .5, 0], [0, 1, .25], [.5, 0, 1], [0, .25, -2], [3, 3, 3]], np.float32)
TETS = np.array([[0, 1, 2, 3], [2, 0, 1, 4]])


def _case(case, nenv):
    rng = np.random.default_rng(140)
    mesh = TETS[:1] if case in ('linear', 'constant') else TETS
    if case == 'empty':
        mesh = TETS[:0]
    shape = (nenv, len(mesh))
    current = (REFERENCE + rng.uniform(-.15, .15, (nenv, 6, 3))).astype(np.float32)
    temperature = rng.uniform(1, 5, (nenv, 6)).astype(np.float32)
    temperature[:, -1] = -0.
    options = dict(current=current, temperature=temperature, heat_capacity=rng.uniform(1, 6, shape).astype(np.float32),
                   source=rng.uniform(-2, 2, shape).astype(np.float32),
                   corner_source=rng.uniform(-5, 5, (*shape, 4)).astype(np.float32),
                   dt=rng.uniform(.01, .5, nenv).astype(np.float32), fixed=rng.random(temperature.shape) < .3,
                   cumulative_heat=rng.uniform(-1, 1, nenv).astype(np.float32))
    if case == 'constant':
        options.update(source=-3, corner_source=0, heat_capacity=4, fixed=False, dt=.5)
    elif case == 'linear':
        options.update(source=0, corner_source=[0, 20, 0, 0], fixed=False)
    elif case == 'flat':
        current[:, 3] = current[:, 0]
    elif case == 'inverted':
        current[:, [1, 2]] = current[:, [2, 1]]
    elif case == 'fixed':
        options['fixed'][:, 0] = True
        options['fixed'][0] = True
        temperature[:, 0] = -0.
    elif case == 'zero':
        options.update(dt=0, cumulative_heat=9)
        temperature[:] = -0.
    return mesh, options


def _kernel_check(result, expected, mesh, options):
    assert result._fields == expected._fields
    scale = np.zeros_like(expected.nodal_heat, dtype=np.float64)
    for row, nodes in enumerate(mesh):
        scale[:, nodes] += abs(expected.element_power[:, row].astype(float))
    scale *= np.broadcast_to(options['dt'], expected.input_heat.shape)[:, None]
    scales = dict(nodal_heat=scale, input_heat=abs(expected.nodal_heat.astype(float)).sum(axis=1),
                  cumulative_heat=abs(np.asarray(options['cumulative_heat'], float)) + abs(expected.input_heat))
    for name, actual, reference in zip(expected._fields, result, expected, strict=True):
        assert actual.shape == reference.shape and actual.dtype == reference.dtype == np.float32
        assert np.isfinite(actual).all()
        error = abs(actual.astype(float) - reference)
        bound = 16 * np.finfo(np.float32).eps * (1 + scales.get(name, abs(reference.astype(float))))
        ratio = (error / bound).max(initial=0.)
        assert ratio <= 1, (name, ratio)
    fixed = np.broadcast_to(options['fixed'], expected.temperature.shape)
    silent = fixed | (expected.nodal_capacity == 0) | (expected.delta_temperature == 0)
    assert result.temperature[silent].tobytes() == options['temperature'][silent].tobytes()
    assert result.delta_temperature[silent].tobytes() == expected.delta_temperature[silent].tobytes()
    assert result.fixed_heat[~fixed].tobytes() == expected.fixed_heat[~fixed].tobytes()
    assert result.nodal_capacity[:, -1].tobytes() == expected.nodal_capacity[:, -1].tobytes()
    assert result.nodal_heat[:, -1].tobytes() == expected.nodal_heat[:, -1].tobytes()


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize(('case', 'volume', 'nenv'), [
    ('constant', 'reference', 1), ('linear', 'current', 7), ('shared', 'reference', 7),
    ('shared', 'current', 129), ('fixed', 'current', 7), ('flat', 'current', 7),
    ('flat', 'reference', 1), ('inverted', 'current', 7), ('zero', 'current', 7), ('empty', 'current', 1),
])
def test_fields(level, case, volume, nenv, monkeypatch, tmp_path):
    import nki

    from neuron_sim.fem.thermal.fem_volume_heat import kernel as fem
    from neuron_sim.runtime.conv import CAPACITY

    mesh, options = _case(case, nenv)
    expected = numpy_ref(REFERENCE, mesh, volume=volume, **options)
    group = 2 if case == 'inverted' else 1
    kernel = fem.build(REFERENCE, mesh, G=group, volume=volume)
    assert 0 < kernel.sbuf_peak <= CAPACITY
    width = 128 * group
    batches = (nenv + width - 1) // width
    if level == 'nki':
        with patch.object(nki, 'simulate', wraps=nki.simulate) as launch:
            result = kernel.run(**options)
        assert launch.call_count == batches
        assert all(call.args == (kernel.function,) for call in launch.call_args_list)
    else:
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
        compiler = compiled_support.namespace()
        folders = []

        def compiled(*args):
            folder = tmp_path / str(len(folders))
            folder.mkdir()
            folders.append(folder)
            neff, outputs = compiler['compile_trn2'](kernel.function, *args, artifacts_dir=str(folder),
                                                    simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            assert compiler['instruction_counts'](folder)['TENSOR_TENSOR'] > 0
            assert all(output.dtype == np.float32 for output in outputs)
            return outputs

        monkeypatch.setattr(kernel, 'simulate_batch', compiled)
        result = kernel.run(**options)
        assert len(folders) == batches
    _kernel_check(result, expected, mesh, options)
    if case == 'flat' and volume == 'current':
        np.testing.assert_array_equal(result.element_power[:, 0], 0.)
    if case == 'fixed':
        np.testing.assert_array_equal(result.fixed_heat[0], -result.nodal_heat[0])


@pytest.mark.simulator
def test_nki_no_nodes():
    from neuron_sim.fem.thermal.fem_volume_heat import kernel as fem

    args = (REFERENCE[:0], TETS[:0], np.empty((1, 0, 3), np.float32), 1, np.empty((1, 0), np.float32), .5)
    result = fem.fem_volume_heat(*args, cumulative_heat=3)
    for actual, reference in zip(result, numpy_ref(*args, cumulative_heat=3), strict=True):
        np.testing.assert_array_equal(actual, reference, strict=True)


@pytest.mark.simulator
@pytest.mark.parametrize('invalid', ['degenerate', 'index', 'capacity', 'step', 'mask', 'source', 'volume'])
def test_nki_invalid(invalid):
    from neuron_sim.fem.thermal.fem_volume_heat import kernel as fem

    mesh, options = _case('shared', 1)
    mesh = mesh.copy()
    if invalid == 'degenerate':
        mesh[1, 3] = mesh[1, 0]
    elif invalid == 'index':
        mesh[1, 3] = len(REFERENCE)
    else:
        options.update(dict(capacity=dict(heat_capacity=0), step=dict(dt=-1), mask=dict(fixed=1),
                            source=dict(source=np.nan), volume=dict(volume='signed'))[invalid])
    with pytest.raises((ValueError, TypeError, IndexError)) as error:
        numpy_ref(REFERENCE, mesh, **options)
    with pytest.raises(type(error.value)):
        fem.fem_volume_heat(REFERENCE, mesh, **options)


def _thermal_case(case, nenv):
    rng = np.random.default_rng(160)
    reference = REFERENCE.copy()
    tets = TETS.copy()
    faces = np.array([[3, 1, 0], [4, 0, 2]], np.int32)
    current = (reference + rng.uniform(-.2, .2, (nenv, 6, 3))).astype(np.float32)
    state = rng.uniform(-2, 3, (nenv, 6)).astype(np.float32)
    state[:, -1] = -0.
    active = np.ones((nenv, 2), bool)
    fixed = np.zeros_like(state, bool)
    insulated = np.zeros_like(active)
    material = rng.uniform(.1, 2, active.shape).astype(np.float32)
    capacity = rng.uniform(1, 5, state.shape).astype(np.float32)
    dt = rng.uniform(.02, .25, nenv).astype(np.float32)
    if case == 'uniform':
        state.fill(3.)
        insulated[:] = True
    elif case == 'linear':
        reference[1:4] = np.eye(3)
        tets, faces = tets[:1], faces[:0]
        state[0] = [-0., 1, -2, 3, 0, -0.]
        material.fill(6.)
        dt.fill(1.)
    elif case == 'shared':
        faces = faces[:0]
    elif case == 'release':
        fixed[:, 0] = True
        state[:, 0] = -0.
        capacity[:, 0] = 0
    elif case == 'collapsed':
        current[:, 3] = current[:, 1]
        reference[4] = reference[0]
        material[:, 1] = np.nan
    elif case == 'inactive':
        active[::2, 0] = False
        active[1::2, 1] = False
        material[~active] = np.nan
    elif case == 'mixed':
        fixed[:] = rng.random(state.shape) < .3
        active[:] = rng.random(active.shape) > .25
        insulated[:] = rng.random(active.shape) < .2
        dt[0] = 0
        active[-1] = True
        fixed[-1] = False
        insulated[-1] = False
    elif case == 'repeated':
        tets[1, 3] = 1
        faces = faces[:1]
        material[:, 1] = -1
    return dict(reference=reference, tets=tets, faces=faces, current=current, temperature=state, capacity=capacity,
                conductivity=material[:, :len(tets)], dt=dt, active=active[:, :len(tets)], fixed=fixed,
                ambient=rng.uniform(0, 5, (nenv, len(faces))).astype(np.float32),
                coefficient=np.array([2, 3], np.float32)[:len(faces)], insulated=insulated[:, :len(faces)])


def _check_conduction(result, expected, args):
    assert result._fields == expected._fields == BINDING.writes
    for name, actual, reference in zip(BINDING.writes, result, expected, strict=True):
        assert actual.shape == reference.shape and actual.dtype == reference.dtype == np.float32
        assert np.isfinite(actual).all()
        error = abs(actual.astype(float) - reference)
        bound = 16 * np.finfo(np.float32).eps * (1 + abs(reference.astype(float)))
        ratio = error / bound
        assert ratio.max() <= 1, (name, ratio.max())
    fixed = args['fixed']
    silent = fixed | (expected.nodal_heat == 0)
    assert result.temperature[silent].tobytes() == args['temperature'][silent].tobytes()
    assert result.fixed_heat[~fixed].tobytes() == expected.fixed_heat[~fixed].tobytes()
    for name in ('conducted_heat', 'surface_heat', 'nodal_heat'):
        zero = getattr(expected, name) == 0
        assert getattr(result, name)[zero].tobytes() == getattr(expected, name)[zero].tobytes()
    for name in ('gradient', 'flux'):
        inactive = ~args['active']
        assert getattr(result, name)[inactive].tobytes() == getattr(expected, name)[inactive].tobytes()


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize(('case', 'nenv', 'steps'), [
    ('uniform', 1, 1), ('linear', 1, 1), ('shared', 7, 1), ('material', 7, 2), ('convection', 7, 2),
    ('release', 7, 2), ('collapsed', 7, 1), ('inactive', 7, 1), ('repeated', 7, 1), ('mixed', 129, 1),
    ('remesh', 7, 2), ('advance', 7, 3),
])
def test_conduction(level, case, nenv, steps, tmp_path, monkeypatch):
    import nki

    from neuron_sim.fem.thermal.fem_volume_heat import kernel as fem
    from neuron_sim.runtime.conv import CAPACITY
    from tests.support.kernel_contract_checks import simulator_only

    args = _thermal_case(case, nenv)
    group = 2 if case == 'inactive' else 1
    kernel = fem.build_conduction(len(args['reference']), len(args['tets']), len(args['faces']), G=group)
    assert (kernel.segment, kernel.reads, kernel.writes) == (BINDING.segment, BINDING.reads, BINDING.writes)
    assert 0 < kernel.sbuf_peak <= CAPACITY
    batches = (nenv + 128 * group - 1) // (128 * group)
    folders = []
    if level == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
        compiler = compiled_support.namespace()

        def compiled(*inputs):
            folder = tmp_path / str(len(folders))
            folder.mkdir()
            folders.append(folder)
            neff, outputs = compiler['compile_trn2'](kernel.function, *inputs, artifacts_dir=str(folder),
                                                    simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            assert compiler['instruction_counts'](folder)['TENSOR_REDUCE'] > 0
            assert all(output.dtype == np.float32 for output in outputs)
            return outputs

        monkeypatch.setattr(kernel, 'simulate_batch', compiled)

    for step in range(steps):
        if step and case == 'material':
            args['conductivity'][:, 0] = 0
            args['conductivity'][:, 1] *= 2
        elif step and case == 'convection':
            args['insulated'][:] = True
        elif step and case == 'release':
            args['fixed'][:] = False
            args['capacity'][:, 0] = 2
        elif step and case == 'remesh':
            args['reference'][1, 0] += .25
            args['tets'] = args['tets'][::-1, [1, 0, 2, 3]]
            args['faces'] = np.array([[1, 2, 4], [1, 2, 3]])
        expected = conduction(**args)
        if level == 'nki':
            with simulator_only(), patch.object(nki, 'simulate', wraps=nki.simulate) as launch:
                result = kernel.run(**args)
            assert launch.call_count == batches
            assert all(call.args == (kernel.function,) for call in launch.call_args_list)
        else:
            result = kernel.run(**args)
            assert len(folders) == (step + 1) * batches
        _check_conduction(result, expected, args)
        if case == 'linear':
            np.testing.assert_array_equal(result.flux[0, 0], [-6, 12, -18])
            np.testing.assert_array_equal(result.conducted_heat[0], [2, -1, 2, -3, 0, 0])
        elif case == 'release':
            assert np.any(result.temperature[:, 0] != 0) == bool(step)
            assert np.any(result.fixed_heat[:, 0] != 0) == (not step)
        elif case == 'convection':
            assert np.any(result.surface_heat != 0) == (not step)
        if case in ('advance', 'release'):
            args['temperature'] = result.temperature


@pytest.mark.simulator
@pytest.mark.parametrize('invalid', ['interior', 'duplicate', 'index', 'capacity', 'material', 'mask'])
def test_nki_conduction_invalid(invalid):
    from neuron_sim.fem.thermal.fem_volume_heat import kernel as fem

    args = _thermal_case('mixed', 7)
    if invalid == 'interior':
        args['faces'][0] = [0, 1, 2]
    elif invalid == 'duplicate':
        args['faces'][1] = args['faces'][0, ::-1]
    elif invalid == 'index':
        args['tets'][0, 1] = 6
    elif invalid == 'capacity':
        args['capacity'][-1] = 0
    elif invalid == 'material':
        args['conductivity'][-1] = -1
    else:
        args['fixed'] = 1
    with pytest.raises((ValueError, TypeError, IndexError)) as error:
        conduction(**args)
    with pytest.raises(type(error.value)):
        fem.fem_volume_conduction(**args)
