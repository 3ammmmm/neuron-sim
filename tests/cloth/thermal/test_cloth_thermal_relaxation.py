"""Analytic relaxation and a side-length virtual-work assembly reference, then the kernel against the reference.

The kernel cases replay independent float32 histories through both NKI execution levels.
"""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.cloth.thermal.cloth_thermal_relaxation.reference import cloth_thermal_relaxation
from neuron_sim.cloth.thermal.cloth_thermal_relaxation.reference import cloth_thermal_relaxation as numpy_ref
from tests.support import compiled as compiled_support

UV = np.array([[0., 0.], [2., 0.], [0., 1.]])
FACE = np.array([[0, 1, 2]])
LOADED = np.array([[[0., 0., 0.], [2.5, 0., 0.], [.25, .75, 0.]]])
STRAIN = np.array([9/32, -3/16, 5/16])
BASE = np.array([2., 1., .5])
MODULUS = np.array([[1., 2., .75], [3., .25, 1.]])
TIME = np.array([[.25, 1., 2.], [2., .5, .75]])
RATE = np.array([1/16, 1/32, 1/8])


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _check(actual, expected, terms=None):
    expected = np.asarray(expected, dtype=np.float64)
    scale = np.abs(expected) if terms is None else terms
    ratio = np.abs(actual.astype(float) - expected) / (16 * np.finfo(actual.dtype).eps * (1 + scale))
    assert ratio.max() <= 1, ratio.max()


def _step(dtype, **changes):
    inputs = dict(reference=UV.astype(dtype), position=LOADED.astype(dtype), faces=FACE,
                  temperature=np.array([[16, 21, 23]], dtype), reference_temperature=20, stiffness=BASE,
                  branch_stiffness=MODULUS, reference_time=TIME, shift_rate=RATE, dt=.25)
    inputs.update(changes)
    result = cloth_thermal_relaxation(**inputs)
    assert all(field.dtype == dtype for field in result[:-1])
    assert result.valid.dtype == np.bool_
    return result


@pytest.mark.parametrize('delta', [-8, 0, 8])
def test_constant_strain(dtype, delta):
    initial = np.array([[.125, -.25, 0], [-.125, 0, .25]], dtype)
    history = initial.copy()
    tau = TIME / np.exp(delta * RATE)
    elapsed = 0
    previous = .5 * MODULUS * (STRAIN - initial)**2
    for step in (0, .125, .375, 1., 4.):
        before = history.copy()
        result = _step(dtype, temperature=np.array([[16, 21, 23]], dtype) + delta, dt=step, history=history)
        np.testing.assert_array_equal(history, before)
        elapsed += step
        elastic = (STRAIN - initial) * np.exp(-elapsed / tau)
        stored = .5 * MODULUS * elastic**2
        assert result.valid.all()
        np.testing.assert_array_equal(result.face_temperature, 20 + delta)
        np.testing.assert_array_equal(result.strain, STRAIN[None, None])
        _check(result.relaxation_time, tau)
        _check(result.history, STRAIN - elastic)
        _check(result.branch_stress, MODULUS * elastic)
        _check(result.stress, BASE * STRAIN + (MODULUS * elastic).sum(axis=0))
        _check(result.branch_energy, stored)
        _check(result.dissipation, previous - stored)
        assert (result.dissipation >= 0).all()
        if step == 0:
            np.testing.assert_array_equal(result.history, initial[None, None])
            np.testing.assert_array_equal(result.dissipation, 0)
        if delta == 0:
            np.testing.assert_array_equal(result.relaxation_time, TIME[None, None])
        previous, history = stored, result.history


def test_load_hold_unload(dtype):
    rest = np.pad(UV, ((0, 0), (0, 1)))[None].astype(dtype)
    history = 0
    clock = np.zeros_like(TIME)
    for delta, step in [(0, .125), (8, .25), (-4, .5)]:
        clock += step * np.exp(RATE * delta) / TIME
        result = _step(dtype, temperature=np.full((1, 3), 20 + delta, dtype), history=history, dt=step)
        _check(result.history, STRAIN * (1 - np.exp(-clock)))
        history = result.history
    held = STRAIN * (1 - np.exp(-clock))
    for count in range(1, 4):
        result = _step(dtype, position=rest, history=history)
        residual = held * np.exp(-count * .25 / TIME)
        _check(result.history, residual)
        _check(result.stress, -(MODULUS * residual).sum(axis=0))
        _check(result.branch_energy, .5 * MODULUS * residual**2)
        history = result.history


def _side_solution(uv, points, stress=None):
    sides = np.roll(points, -1, axis=1) - points
    du, dv = (np.roll(uv, -1, axis=0) - uv).T
    system = np.column_stack((du**2, dv**2, du * dv))
    if stress is None:
        changes = (sides**2).sum(axis=2) - du**2 - dv**2
        return np.linalg.solve(system, changes.T).T / 2
    area = abs(du[0] * dv[1] - dv[0] * du[1]) / 2
    weights = np.linalg.solve(system.T, stress.T).T
    pulls = area * weights[..., None] * sides
    return pulls - np.roll(pulls, 1, axis=1)


@pytest.mark.parametrize('count', [1, 7, 129])
def test_shared_nodes(dtype, count):
    rng = np.random.default_rng(4608)
    uv = np.array([[0, 0], [2, 0], [.5, 1], [3.5, 1], [3, 2]], dtype)
    faces = np.array([[0, 1, 2], [1, 2, 3]])
    position = (np.pad(uv, ((0, 0), (0, 1))) + rng.uniform(-.25, .25, (count, 5, 3))).astype(dtype)
    temperature = rng.uniform(12, 28, (count, 5)).astype(dtype)
    old = rng.uniform(-.25, .25, (count, 2, 2, 3)).astype(dtype)
    step = rng.uniform(.1, .5, (count, 1)).astype(dtype)
    base = np.stack((BASE, BASE[::-1]))
    moduli = np.stack((MODULUS, MODULUS[::-1]))
    active = rng.random((count, 2)) > .25
    active[-1] = True
    result = _step(dtype, reference=uv, position=position, faces=faces, temperature=temperature,
                   stiffness=base, branch_stiffness=moduli, dt=step, history=old, active=active)
    np.testing.assert_array_equal(result.valid, active)
    np.testing.assert_array_equal(result.history[~active], old[~active])
    forces = np.zeros_like(position, dtype=float)
    terms = np.zeros_like(forces)
    for index, vertices in enumerate(faces):
        points = position[:, vertices].astype(float)
        material = uv[vertices].astype(float)
        strain = _side_solution(material, points)
        mean = temperature[:, vertices].astype(float).sum(axis=1) / 3
        tau = TIME / np.exp((mean[:, None, None] - 20) * RATE)
        decay = np.exp(-step.astype(float)[..., None] / tau)
        gap = strain[:, None] - old[:, index]
        branch = moduli[index] * gap * decay
        stress = base[index] * strain + branch.sum(axis=1)
        corners = _side_solution(material, points, stress)
        energy = .5 * (1, 1.5)[index] * moduli[index] * gap**2
        enabled = active[:, index]
        for field, expected in [(result.face_temperature, mean), (result.strain, strain),
                                (result.relaxation_time, tau), (result.branch_stress, branch),
                                (result.stress, stress), (result.face_force, corners),
                                (result.branch_energy, energy * decay**2),
                                (result.dissipation, energy * (1 - decay**2))]:
            np.testing.assert_array_equal(field[~enabled, index], 0)
            _check(field[enabled, index], expected[enabled])
        _check(result.history[enabled, index], (strain[:, None] - gap * decay)[enabled])
        corners[~enabled] = 0
        forces[:, vertices] += corners
        terms[:, vertices] += np.abs(corners)
    _check(result.node_force, forces, terms)
    np.testing.assert_array_equal(result.node_force[:, 4], 0)


def _loaded_force(stress):
    warp, weft, shear = stress
    first = -np.array([1.25 * warp + .25 * shear, .75 * shear, 0]) / 2
    second = -np.array([1.25 * shear + .25 * weft, .75 * weft, 0])
    return np.array([-first - second, first, second])


def test_swap_axes(dtype):
    order = [1, 0, 2]
    history = np.array([[.125, 0, -.125], [.25, -.25, 0]], dtype)
    temperature = np.full((1, 3), 24, dtype)
    swapped = _step(dtype, reference=UV[FACE][..., ::-1].astype(dtype), temperature=temperature,
                    history=history[:, order], stiffness=BASE[order], branch_stiffness=MODULUS[:, order],
                    reference_time=TIME[:, order], shift_rate=RATE[order])
    tau = TIME * np.exp(-4 * RATE)
    elastic = (STRAIN - history) * np.exp(-.25 / tau)
    stress = BASE * STRAIN + (MODULUS * elastic).sum(axis=0)
    _check(swapped.relaxation_time, tau[:, order])
    _check(swapped.history, (STRAIN - elastic)[:, order])
    _check(swapped.stress, stress[order])
    _check(swapped.node_force, _loaded_force(stress))


def test_rigid_motion(dtype):
    rotation = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype)
    moved = _step(dtype, position=LOADED.astype(dtype) @ rotation + 3)
    elastic = STRAIN * np.exp(-.25 / TIME)
    stress = BASE * STRAIN + (MODULUS * elastic).sum(axis=0)
    _check(moved.strain, STRAIN)
    _check(moved.history, STRAIN - elastic)
    _check(moved.stress, stress)
    _check(moved.node_force, _loaded_force(stress) @ rotation)
    rest = np.pad(UV, ((0, 0), (0, 1)))[None].astype(dtype)
    rigid = _step(dtype, position=rest @ rotation - 1)
    for field in rigid[3:-1]:
        np.testing.assert_array_equal(field, 0)


@pytest.mark.parametrize('inactive', [True, False])
def test_freeze_and_resume(dtype, inactive):
    history = np.full((1, 1, 2, 3), .125, dtype)
    reference = UV.astype(dtype)
    if not inactive:
        reference[2] = reference[1] / 2
    frozen = _step(dtype, reference=reference, active=not inactive, history=history)
    assert not frozen.valid.any()
    np.testing.assert_array_equal(frozen.history, history)
    for field in frozen[:3] + frozen[4:-1]:
        np.testing.assert_array_equal(field, 0)
    resumed = _step(dtype, history=frozen.history)
    _check(resumed.history, STRAIN + (.125 - STRAIN) * np.exp(-.25 / TIME))


@pytest.mark.parametrize('change', [dict(dt=-1), dict(reference_time=0), dict(stiffness=-1),
                                    dict(shift_rate=np.nan), dict(branch_stiffness=-MODULUS)])
def test_invalid_parameters(dtype, change):
    with pytest.raises(ValueError):
        _step(dtype, **change)


def _inputs(case, count):
    uv = np.array([[0, 0], [2, 0], [0, 1], [2, 1], [1, 0]], np.float32)
    faces = np.array([[0, 1, 2], [1, 2, 3]])
    if case == 'degenerate':
        faces = np.array([[0, 1, 2], [1, 2, 3], [0, 4, 1]])
    rest = np.pad(uv, ((0, 0), (0, 1)))
    if case == 'axes':
        uv = uv[faces].copy()
        uv[0] = uv[0, :, ::-1]
        uv[1] = uv[1] @ np.array([[1, .25], [-.5, 1]], np.float32)
    rng = np.random.default_rng(146 + count)
    position = np.broadcast_to(rest, (count, *rest.shape)).copy()
    position[:, 1] += [.375, -.125, .25]
    position[:, 2] += [.25, -.25, -.125]
    position += rng.uniform(-.06, .06, position.shape).astype(np.float32)
    temperature = rng.integers(12, 29, position.shape[:2]).astype(np.float32)
    branches = 1 if case == 'axes' else 3 if case == 'tail' else 2
    shape = (count, len(faces), branches, 3)
    history = rng.uniform(-.2, .2, shape).astype(np.float32)
    data = dict(reference=uv, faces=faces, position=position, temperature=temperature,
                reference_temperature=np.arange(len(faces), dtype=np.float32) + 19,
                stiffness=[2., 1.25, .625], branch_stiffness=rng.uniform(.2, 2, shape).astype(np.float32),
                reference_time=rng.uniform(.125, 2, shape[1:]).astype(np.float32),
                shift_rate=rng.uniform(.015, .11, (branches, 3)).astype(np.float32),
                active=np.ones(shape[:2], bool), dt=.125)
    return data, history, rest


def _kernel_check(actual, expected, data, previous, step):
    np.testing.assert_array_equal(actual.valid, expected.valid, strict=True)
    frozen = ~expected.valid | (np.broadcast_to(data['dt'], expected.valid.shape) == 0)
    np.testing.assert_array_equal(actual.history[frozen], previous[frozen])
    np.testing.assert_array_equal(actual.dissipation[frozen], 0.)
    assert (actual.branch_energy >= 0).all() and (actual.dissipation >= 0).all()
    terms = np.zeros_like(expected.node_force, dtype=float)
    np.add.at(terms, (slice(None), data['faces']), np.abs(expected.face_force))
    ratios = {}
    peak = 0.
    for name in expected._fields[:-1]:
        value, ref = getattr(actual, name), getattr(expected, name)
        assert value.dtype == ref.dtype == np.float32 and value.shape == ref.shape
        assert np.isfinite(value).all()
        if name not in ('node_force', 'history'):
            np.testing.assert_array_equal(value[~expected.valid], 0.)
        error = abs(value.astype(float) - ref)
        peak = max(peak, error.max(initial=0.))
        scale = (terms + 1) * step if name == 'node_force' else abs(ref.astype(float)) + 1
        ratios[name] = float((error / (16 * np.finfo(np.float32).eps * scale)).max(initial=0.))
        assert ratios[name] <= 1, (name, step, ratios[name])


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,count', [
    ('thermal', 1), ('axes', 7), ('unload', 7), ('freeze', 7), ('degenerate', 7), ('tail', 129),
])
def test_replay(level, case, count, tmp_path):
    from neuron_sim.cloth.thermal.cloth_thermal_relaxation import kernel
    from neuron_sim.runtime.conv import Kernel
    from tests.support.kernel_contract_checks import simulator_only

    data, history, rest = _inputs(case, count)
    reference_history = history.copy()
    program = kernel.build(data['reference'], data['faces'], len(rest), history.shape[2])
    assert program.writes == kernel.ClothThermalRelaxation._fields
    launches = 0

    def compiled(program, *args):
        nonlocal launches
        launches += 1
        folder = tmp_path / str(launches)
        folder.mkdir()
        compile_trn2 = compiled_support.namespace()['compile_trn2']
        neff, outputs = compile_trn2(program.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert np.isin(outputs[-1], [0., 1.]).all()
        return outputs

    for index in range(3 if case in ('freeze', 'thermal') else 2):
        if index:
            data['temperature'] += 9 if index == 1 else -15
            data['dt'] = .375
        if case == 'unload' and index:
            data['position'][:] = rest
        if case == 'freeze':
            data['active'][::2, 0] = index != 1
            data['active'][1::2, 1] = index != 1
        if case == 'degenerate':
            data['branch_stiffness'][:, -1] = np.nan
            data['reference_time'][-1] = 0
            data['position'][:, 4] = np.nan
        if case == 'tail':
            data['active'][-1, 1] = index == 1
            data['dt'] = np.linspace(0, .25, count, dtype=np.float32)[:, None]
            data['dt'][1] = 1e-7
        if case == 'axes' and not index:
            data['dt'] = 0.
        expected = numpy_ref(**data, history=reference_history)
        before = history.copy()
        with patch.object(kernel, 'build', return_value=program):
            with simulator_only() if level == 'nki' else patch.object(Kernel, 'simulate_batch', compiled):
                actual = kernel.cloth_thermal_relaxation(**data, history=history)
        np.testing.assert_array_equal(history, before)
        _kernel_check(actual, expected, data, before, index + 1)
        history, reference_history = actual.history, expected.history
    if level == 'trn2':
        assert launches == (index + 1) * ((count + 127) // 128)


@pytest.mark.simulator
def test_equilibrium_only():
    from neuron_sim.cloth.thermal.cloth_thermal_relaxation import kernel
    from tests.support.kernel_contract_checks import simulator_only

    data, _, _ = _inputs('thermal', 7)
    data.update(branch_stiffness=np.empty((0, 3), np.float32), reference_time=1., shift_rate=0.)
    expected = numpy_ref(**data)
    with simulator_only():
        actual = kernel.cloth_thermal_relaxation(**data, G=2)
    _kernel_check(actual, expected, data, expected.history, 1)
