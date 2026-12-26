"""Independent affine-element and heat-balance checks for cloth diffusion.

Two independent execution levels against the float32 reference step.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.cloth.thermal.cloth_heat_diffusion.reference import cloth_heat_diffusion
from neuron_sim.cloth.thermal.cloth_heat_diffusion.reference import cloth_heat_diffusion as numpy_ref
from tests.support import compiled
from tests.support.chip_probe import resources

_FACES = np.array([[0, 1, 2], [3, 2, 1]])
_SQUARE = [[0, 0], [1, 0], [0, 1], [1, 1]]


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_check(actual, expected, scale=None):
    assert actual.shape == expected.shape
    bound = 16 * np.finfo(actual.dtype).eps * (1 + (abs(expected) if scale is None else scale))
    ratio = abs(actual.astype(float) - expected) / bound
    assert ratio.max() <= 1, ratio.max()


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_element_matrix(dtype, nenv):
    faces = np.array([[0, 1, 2], [2, 3, 1], [4, 2, 0]])
    reference = np.array([[[0, 0], [1.3, .2], [-.4, 1.1]],
                          [[1, 0], [.1, -.3], [.4, 1.2]],
                          [[-.3, 1], [.6, 1.5], [0, 0]]], dtype)
    rng = np.random.default_rng(25025)
    temperature = rng.uniform(-2, 3, (nenv, 5)).astype(dtype)
    warp, weft, thickness, capacity = rng.uniform(.5, 2, (4, nenv, 3)).astype(dtype)
    source = rng.uniform(-1, 1, temperature.shape).astype(dtype)
    fixed = rng.random(temperature.shape) < .3
    dt = rng.uniform(.001, .01, nenv).astype(dtype)
    result = cloth_heat_diffusion(reference, faces, warp, weft, thickness, capacity, temperature, dt,
                                  source=source, fixed=fixed)
    assert all(field.dtype == dtype for field in result[:-1])
    assert result.valid.dtype == np.bool_ and result.valid.shape == (nenv, 3)
    assert result.valid.all()
    state = temperature.astype(float)
    lumped = np.zeros_like(state)
    power = source.astype(float)
    scale = abs(power)
    for index, nodes in enumerate(faces):
        affine = np.column_stack((np.ones(3), reference[index]))
        basis = np.linalg.solve(affine, np.eye(3))[1:]
        volume = abs(np.linalg.det(affine)) / 2 * thickness[:, index].astype(float)
        tensor = np.stack((warp[:, index], weft[:, index]), axis=1).astype(float)[:, :, None] * np.eye(2)
        matrix = volume[:, None, None] * (basis.T @ tensor @ basis)
        terms = -matrix * state[:, None, nodes]
        gradient = state[:, nodes] @ basis.T
        _reference_check(result.gradient[:, index], gradient)
        _reference_check(result.heat_flux[:, index], -(tensor @ gradient[..., None])[..., 0])
        _reference_check(result.face_power[:, index], terms.sum(-1), abs(terms).sum(-1))
        power[:, nodes] += terms.sum(-1)
        scale[:, nodes] += abs(terms).sum(-1)
        lumped[:, nodes] += (volume * capacity[:, index] / 3)[:, None]
    reaction = np.where(fixed, -power, 0)
    _reference_check(result.nodal_capacity, lumped)
    _reference_check(result.nodal_power, power, scale)
    _reference_check(result.fixed_power, reaction, np.where(fixed, scale, 0))
    _reference_check(result.temperature, state + dt[:, None] * (power + reaction) / lumped)
    np.testing.assert_array_equal(result.temperature[fixed], temperature[fixed])
    np.testing.assert_array_equal(result.fixed_power[~fixed], 0)


@pytest.mark.parametrize('swap', [False, True])
@pytest.mark.parametrize('order', [[0, 1, 2], [1, 0, 2], [2, 0, 1]])
def test_material_axes(dtype, swap, order):
    reference = np.array([[0, 0], [2, 0], [0, 1]], dtype)
    state = np.array([[10, 16, 8]], dtype)
    if swap:
        reference = reference[:, ::-1]
    result = cloth_heat_diffusion(reference, np.array([order]), 2, 5, .5, 6, state, .25)
    np.testing.assert_array_equal(result.gradient[0, 0], [-2, 3] if swap else [3, -2])
    np.testing.assert_array_equal(result.heat_flux[0, 0], [4, -15] if swap else [-6, 10])
    power = np.array([[1.75, -3.75, 2] if swap else [-3.5, -1.5, 5]], dtype)
    np.testing.assert_array_equal(result.face_power[:, 0], power[:, order])
    np.testing.assert_array_equal(result.nodal_power, power)
    np.testing.assert_array_equal(result.temperature, state + .25 * power)


@pytest.mark.parametrize('loaded', [False, True])
def test_shared_heat_balance(dtype, loaded):
    state = np.array([[0, 2, 4, 8]], dtype)
    source = np.array([[1, -2, 3, 0]], dtype) * loaded
    fixed = np.array([[False, loaded, False, False]])
    result = cloth_heat_diffusion(np.array(_SQUARE, dtype), _FACES, 2, 1, [1, 2], [6, 3], state, .25,
                                  source=source, fixed=fixed)
    np.testing.assert_array_equal(result.face_power, [[[4, -2, -2], [-14, 8, 6]]])
    np.testing.assert_array_equal(result.nodal_capacity, [[1, 2, 2, 1]])
    np.testing.assert_array_equal(result.nodal_power, [[4, 4, 6, -14]] + source)
    np.testing.assert_array_equal(result.fixed_power, np.array([[0, -2, 0, 0]]) * loaded)
    stored = np.sum((result.temperature - state) * result.nodal_capacity)
    assert stored == .25 * (source.sum() + result.fixed_power.sum())


def test_constant_field(dtype):
    state = np.full((7, 4), dtype(298.15))
    reference = np.array([[0, .1], [.8, .4], [.2, 1.1], [1.4, 1.6]], dtype)
    result = cloth_heat_diffusion(reference, _FACES, [2, 7], 3, .1, 4, state, 1)
    for field in (result.gradient, result.heat_flux, result.face_power, result.nodal_power, result.fixed_power):
        np.testing.assert_array_equal(field, 0)
    np.testing.assert_array_equal(result.temperature, state)


def test_no_response_paths(dtype):
    state = np.tile(np.array([0, 2, 4, 8], dtype), (4, 1))
    result = cloth_heat_diffusion(np.array(_SQUARE, dtype), _FACES[:1], [[0], [2], [2], [2]], 0,
                                  [[1], [1], [0], [1]], [[6], [0], [6], [6]], state, [1, 1, 1, 0],
                                  source=[1, 1, 1, 3], fixed=[False, True, False, False])
    np.testing.assert_array_equal(result.nodal_capacity, [[1, 1, 1, 0], [0]*4, [0]*4, [1, 1, 1, 0]])
    np.testing.assert_array_equal(result.nodal_power, [[1, 1, 1, 3], [3, -1, 1, 3], [1, 1, 1, 3], [3, -1, 1, 3]])
    np.testing.assert_array_equal(result.fixed_power[:, 1], [-1, 1, -1, 1])
    np.testing.assert_array_equal(result.fixed_power[:, [0, 2, 3]], 0)
    np.testing.assert_array_equal(result.temperature[0], [1, 2, 5, 8])
    np.testing.assert_array_equal(result.temperature[1:], state[1:])


def test_degenerate_neighbors(dtype):
    coords = np.array([_SQUARE[:3], [[0, 0], [0, 0], [1, 2]], [[0, 0], [1, 1], [2, 2]],
                       [[0, 0], [1, 0], [1, np.finfo(dtype).eps / 2]]], dtype)
    state = np.array([[0, 2, 4, 8]], dtype)
    with np.errstate(all='raise'):
        result = cloth_heat_diffusion(coords, _FACES[[0, 1, 1, 1]], 2, 1, 1, 6, state, .25)
    np.testing.assert_array_equal(result.valid, [[True, False, False, False]])
    for field in (result.gradient, result.heat_flux, result.face_power):
        np.testing.assert_array_equal(field[:, 1:], 0)
    np.testing.assert_array_equal(result.nodal_capacity, [[1, 1, 1, 0]])
    np.testing.assert_array_equal(result.temperature, [[1, 1.5, 3.5, 8]])


LIMIT = 16 * np.finfo(np.float32).eps


def _case(case, nenv):
    uv = np.array([[0, 0], [1, 0], [0, 1], [1, 1], [2, 2]], np.float32)
    faces = np.array([[0, 1, 2], [3, 2, 1]], np.int32)
    state = np.tile(np.array([0, 2, 4, 8, -0.], np.float32), (nenv, 1))
    source = np.zeros_like(state)
    fixed = np.zeros_like(state, bool)
    dt = np.full(nenv, .125, np.float32)
    warp, weft, thickness, heat = 2, 1, [1, 2], [6, 3]
    if case == 'isothermal':
        state.fill(298.15)
    elif case == 'swap':
        uv = uv[faces, ::-1]
    elif case == 'zero_capacity':
        heat = 0
        source[:, 4] = 5
        fixed[:, 2] = True
    elif case == 'degenerate':
        uv = uv[faces]
        uv[1, 2] = uv[1, 1]
    elif case == 'single':
        faces = faces[:1]
        thickness, heat = .5, 6
    elif case == 'reversed':
        faces = faces[:, [2, 1, 0]]
    elif case == 'insulated':
        thickness = [0, 1]
        weft = 0
        source[:, 0] = 4
    elif case == 'seam':
        uv = uv[faces]
        uv[1] = [[2.25, .75], [.25, 1.25], [1.5, -.25]]
    elif case in ('mixed', 'trajectory'):
        rng = np.random.default_rng(125)
        uv[3] = [1.25, .875]
        state += rng.uniform(-1, 1, state.shape).astype(np.float32)
        source[:] = rng.uniform(-2, 2, state.shape)
        fixed[:] = rng.random(state.shape) < .3
        warp, weft = rng.uniform(.1, 2, (2, nenv, 2)).astype(np.float32)
        thickness = rng.uniform(.5, 1, (nenv, 1)).astype(np.float32)
        dt[::5] = 0
    else:
        fixed[:, 1] = True
        source[:] = [1, -2, 3, 0, 1]
    return dict(reference=uv, faces=faces, warp=warp, weft=weft, thickness=thickness, heat_capacity=heat,
                temperature=state, dt=dt, source=source, fixed=fixed)


def _compiled(inputs, folder, group):
    from nki import _config

    from neuron_sim.cloth.thermal.cloth_heat_diffusion import kernel as device
    from neuron_sim.runtime import conv as _conv

    compiler = compiled.namespace()
    data = device._pack(**inputs)
    nvertex = data.temperature.shape[1]
    program = device.build(inputs['faces'], nvertex, group)
    outputs = []
    for batch, args in enumerate(program.batches(data)):
        path = folder / str(batch)
        path.mkdir(parents=True)
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, result = compiler['compile_trn2'](program.function, *args, artifacts_dir=str(path),
                                                    simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert '--target trn2' in (path / 'log-neuron-cc.txt').read_text()
        report = resources(path)
        assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        assert report['instructions']['DMA'] == program.instructions['DMA']
        assert np.isin(result[-1], [0, 1]).all()
        outputs.append(result)
    return device._unpack(outputs, data.nenv, len(inputs['faces']), nvertex)


def _kernel_check(actual, expected, inputs):
    np.testing.assert_array_equal(actual.valid, expected.valid, strict=True)
    for name in expected._fields[:-1]:
        got, want = getattr(actual, name), getattr(expected, name)
        assert got.shape == want.shape and got.dtype == want.dtype == np.float32
        assert np.isfinite(got).all()
        error = abs(got.astype(np.float64) - want)
        ratio = error / ((abs(want.astype(np.float64)) + 1) * LIMIT)
        assert ratio.max() <= 1, name
    inactive = inputs['fixed'] | (expected.nodal_capacity == 0) | (inputs['dt'][:, None] == 0)
    np.testing.assert_array_equal(actual.temperature[inactive].view(np.uint32),
                                  inputs['temperature'][inactive].view(np.uint32))
    np.testing.assert_array_equal(actual.fixed_power[~inputs['fixed']].view(np.uint32), 0)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('compiled', marks=pytest.mark.compiled)])
@pytest.mark.parametrize(('case', 'nenv'), [('isothermal', 7), ('swap', 1), ('zero_capacity', 7),
                                          ('degenerate', 1), ('shared', 1), ('mixed', 129), ('reuse', 7),
                                          ('single', 1), ('reversed', 7), ('insulated', 7), ('seam', 1),
                                          ('trajectory', 129)])
def test_diffusion(level, case, nenv, tmp_path):
    from neuron_sim.cloth.thermal.cloth_heat_diffusion import kernel as device
    from tests.support.kernel_contract_checks import simulator_only

    inputs = _case(case, nenv)
    reference = inputs.copy()
    group = 2 if case == 'trajectory' else 1
    stale = None
    for step in range({'reuse': 2, 'trajectory': 3}.get(case, 1)):
        expected = numpy_ref(**reference)
        if level == 'nki':
            with simulator_only():
                actual = device.cloth_heat_diffusion(**inputs, G=group)
        else:
            actual = _compiled(inputs, tmp_path / str(step), group)
        _kernel_check(actual, expected, inputs)
        if case == 'shared':
            np.testing.assert_array_equal(actual.nodal_power, [[5, 2, 9, -14, 1]])
            np.testing.assert_array_equal(actual.nodal_capacity, [[1, 2, 2, 1, 0]])
        if case == 'swap':
            np.testing.assert_array_equal(actual.heat_flux[0, 0], [-8, -2])
        if case == 'reuse' and stale is not None:
            with pytest.raises(AssertionError, match='gradient'):
                _kernel_check(stale, expected, inputs)
            assert not np.array_equal(stale.temperature, actual.temperature)
        stale = actual
        inputs['temperature'] = actual.temperature
        reference['temperature'] = expected.temperature
