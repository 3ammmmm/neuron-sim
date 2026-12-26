"""Analytic loading histories and independent virtual work for active fibers, then two execution levels for
the standalone history and load contract."""

import math
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.fem.material.fem_active_fiber.reference import fem_active_fiber
from neuron_sim.fem.material.fem_active_fiber.reference import fem_active_fiber as numpy_ref
from tests.support import compiled


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _case(dtype, count=1):
    reference = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype)
    return dict(reference=reference, tets=np.array([[0, 1, 2, 3]]), current=np.repeat(reference[None], count, axis=0),
                direction=np.array([[2, 0, 0]], dtype), stiffness=np.array([6], dtype), tau=np.array([1], dtype),
                contraction=np.array([0.5], dtype), ctrl=np.ones((count, 1), dtype),
                activation=np.zeros((count, 1), dtype), dt=math.log(2))


def _reference_check(actual, expected):
    expected = np.asarray(expected, np.float64)
    assert actual.shape == expected.shape
    bound = 16 * np.finfo(actual.dtype).eps * (1 + np.abs(expected))
    ratio = np.max(np.abs(actual.astype(np.float64) - expected) / bound)
    assert ratio <= 1, ratio


@pytest.mark.parametrize('length', [0.5, 0.75, 1, 1.5], ids=['slack', 'free', 'fixed', 'pull'])
def test_axial(dtype, length):
    case = _case(dtype)
    case['current'][0, 1, 0] = length
    result = fem_active_fiber(**case, fixed=[True, True, False, False])
    assert result.active.dtype == np.bool_ and result.active.all()
    assert all(field.dtype == dtype for field in result[1:])
    _reference_check(result.activation, [[0.5]])
    _reference_check(result.active_map, np.diag([0.75, 1, 1])[None, None])
    _reference_check(result.elastic_gradient, np.diag([length / 0.75, 1, 1])[None, None])
    _reference_check(result.elastic_stretch, [[length / 0.75]])
    extension = max(length / 0.75 - 1, 0)
    load = 8 * extension
    _reference_check(result.tension, [[load]])
    _reference_check(result.energy, [[0.5 * extension**2]])
    _reference_check(result.active_work, [[0.5 * (extension**2 - max(length - 1, 0)**2)]])
    _reference_check(result.first_piola, np.diag([load, 0, 0])[None, None])
    force = np.zeros((1, 4, 3))
    force[0, :2, 0] = [load / 6, -load / 6]
    _reference_check(result.element_force, force[:, None])
    _reference_check(result.nodal_force, force)
    _reference_check(result.reaction, -force)
    if length <= 0.75:
        for field in result[5:]:
            np.testing.assert_array_equal(field, 0)


def test_hold_and_saturation(dtype):
    case = _case(dtype, 3)
    case['ctrl'][:, 0] = [-10, 0.5, 10]
    case['activation'].fill(0.25)
    case['dt'] = 0
    held = fem_active_fiber(**case)
    np.testing.assert_array_equal(held.activation, case['activation'])
    np.testing.assert_array_equal(held.active_work, 0)
    case['dt'] = 1000
    with np.errstate(all='raise'):
        saturated = fem_active_fiber(**case)
    np.testing.assert_array_equal(saturated.activation[:, 0], [0, 0.5, 1])
    np.testing.assert_array_equal(saturated.active_map[:, 0, 0, 0], [1, 0.75, 0.5])
    np.testing.assert_array_equal(saturated.nodal_force[0], 0)


def test_switching(dtype):
    case = _case(dtype, 3)
    case['tau'][:] = 0.375
    case['dt'] = 0.125
    history = np.zeros((3, 1))
    stored = np.zeros((3, 1))
    for control in [2, 0, -1, 0.25, 1, 0] * 4:
        case['ctrl'][:, 0] = [control, 1 - control, 0.5]
        before = case['activation'].copy()
        result = fem_active_fiber(**case)
        np.testing.assert_array_equal(case['activation'], before)
        target = np.clip(case['ctrl'].astype(float), 0, 1)
        history = target + (history - target) * math.exp(-1 / 3)
        energy = 0.5 * (history / (2 - history))**2
        _reference_check(result.activation, history)
        _reference_check(result.energy, energy)
        _reference_check(result.active_work, energy - stored)
        stored = energy
        case['activation'] = result.activation


def test_disabled_reset_and_zero_control(dtype):
    case = _case(dtype, 4)
    case['activation'].fill(1)
    case['ctrl'].fill(0)
    case['current'][:, 1, 0] = 1.5
    result = fem_active_fiber(**case, enabled=[[True], [False], [True], [False]], reset=[False, False, True, True])
    np.testing.assert_array_equal(result.active[:, 0], [True, False, True, False])
    _reference_check(result.activation[:, 0], [0.5, 1, 0, 0])
    _reference_check(result.tension[:, 0], [8, 0, 3, 0])
    _reference_check(result.active_work[:, 0], [-1.5, 0, 0, 0])
    for field in result[3:]:
        np.testing.assert_array_equal(field[[1, 3]], 0)


@pytest.mark.parametrize('sign', [-1, 1])
def test_material_rotation(dtype, sign):
    case = _case(dtype)
    case['direction'][0] = [3 * sign, 4 * sign, 0]
    material = np.array([[0.6, -0.8, 0], [0.8, 0.6, 0], [0, 0, 1]])
    world = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
    case['current'][0] = case['reference'] @ material @ np.diag([1.125, 0.5, 2]) @ world.T + [1, 2, 3]
    result = fem_active_fiber(**case)
    _reference_check(result.active_map[0, 0], material @ np.diag([0.75, 1, 1]) @ material.T)
    _reference_check(result.elastic_gradient[0, 0], world @ np.diag([1.5, 0.5, 2]) @ material.T)
    _reference_check(result.first_piola[0, 0], world @ np.diag([4, 0, 0]) @ material.T)
    _reference_check(result.nodal_force.sum(axis=1), np.zeros((1, 3)))
    _reference_check(np.cross(case['current'], result.nodal_force).sum(axis=1), np.zeros((1, 3)))


def _shared(dtype, count):
    reference = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -2], [2, 2, 2]], dtype)
    current = np.repeat(reference[None], count, axis=0)
    current[:, 1, 1] = 0.25
    current[:, 4, 0] = -0.375
    return dict(reference=reference, tets=np.array([[0, 1, 2, 3], [1, 2, 0, 4]]), current=current,
                direction=np.array([[1, 2, 1], [-2, 1, 3]], dtype), stiffness=np.array([2, 3], dtype),
                contraction=np.array([0.25, 0.5], dtype), tau=np.array([1, 0.5], dtype),
                ctrl=np.ones((count, 2), dtype), activation=np.full((count, 2), 0.25, dtype), dt=math.log(2))


def test_shared_energy_difference(dtype):
    case = _shared(dtype, 1)
    fixed = np.array([True, False, True, False, False, True])
    result = fem_active_fiber(**case, fixed=fixed)
    position = case['current'][0].astype(float)
    local = np.zeros((2, 4, 3))
    expected = np.zeros_like(position)
    step = np.cbrt(np.finfo(float).eps)
    for index, nodes in enumerate(case['tets']):
        interpolation = np.column_stack((case['reference'][nodes], np.ones(4)))
        volume = abs(np.linalg.det(interpolation)) / 6
        axis = case['direction'][index].astype(float)
        axis /= np.linalg.norm(axis)
        weights = np.linalg.solve(interpolation.T, np.r_[axis, 0])
        rest = [1 - 0.25 * 0.625, 1 - 0.5 * 0.8125][index]

        def energy(points, weights=weights, rest=rest, volume=volume, modulus=float(case['stiffness'][index])):
            return volume * modulus * max(np.linalg.norm(weights @ points) / rest - 1, 0)**2 / 2

        _reference_check(result.energy[0, index], energy(position[nodes]))
        for vertex, component in np.ndindex(4, 3):
            shift = np.zeros((4, 3))
            shift[vertex, component] = step
            force = (energy(position[nodes] - shift) - energy(position[nodes] + shift)) / (2 * step)
            local[index, vertex, component] = force
            expected[nodes[vertex], component] += force
    for actual, target in [(result.element_force[0], local), (result.nodal_force[0], expected),
                           (result.reaction[0, fixed], -expected[fixed])]:
        if dtype == np.float32:
            _reference_check(actual, target)
        else:
            np.testing.assert_allclose(actual, target, rtol=0, atol=8 * step**2)
    np.testing.assert_array_equal(result.reaction[0, ~fixed], 0)
    np.testing.assert_array_equal(result.nodal_force[0, 5], 0)


@pytest.mark.parametrize('bad', [0, np.inf, np.nan])
def test_invalid_direction(dtype, bad):
    case = _shared(dtype, 1)
    case['direction'][0] = [bad, 0, 0]
    with np.errstate(all='raise'):
        result = fem_active_fiber(**case)
    np.testing.assert_array_equal(result.active, [[False, True]])
    _reference_check(result.activation, [[0.25, 0.8125]])
    np.testing.assert_array_equal(result.active_map[0, 0], np.eye(3))
    for field in result[3:10]:
        np.testing.assert_array_equal(field[0, 0], 0)
    assert result.energy[0, 1] > 0


def test_batch_isolation(dtype):
    case = _shared(dtype, 129)
    case['ctrl'][:, 0] = np.arange(129) / 128
    case['current'][:, 1, 0] = 1 + np.arange(129) / 256
    case['current'][1, 3, 2] = np.nan
    case['current'][4, 4, 2] = np.inf
    case['current'][9, 3, 2] = -1
    case['current'][11, 1] = 0
    case['ctrl'][60, 1] = np.inf
    case['activation'][64, 0] = np.nan
    case['activation'][128, 1] = np.nan
    reset = np.zeros((129, 2), bool)
    reset[128, 1] = True
    with np.errstate(all='raise'):
        result = fem_active_fiber(**case, reset=reset)
    valid = np.ones((129, 2), bool)
    valid[[1, 9, 11, 64], 0] = False
    valid[[4, 11, 60], 1] = False
    np.testing.assert_array_equal(result.active, valid)
    history = np.full((129, 2), 0.25)
    history[64, 0] = history[128, 1] = 0
    target = np.column_stack((np.arange(129) / 128, np.ones(129)))
    _reference_check(result.activation, np.where(valid, history + (target - history) * [0.5, 0.75], history))
    for field in result[3:10]:
        np.testing.assert_array_equal(field[~valid], 0)
    for field in result:
        assert np.isfinite(field).all()
    np.testing.assert_array_equal(result.nodal_force[11], 0)
    for index in [0, 127, 128]:
        axis = np.array([1, 2, 1]) / math.sqrt(6)
        stretch = np.linalg.norm([1 + index / 256, 2.25, 1]) / math.sqrt(6)
        rest = 1 - 0.25 * (0.125 + index / 256)
        _reference_check(result.energy[index, 0], (stretch / rest - 1)**2 / 6)
        _reference_check(result.active_map[index, 0], np.eye(3) - (1 - rest) * np.outer(axis, axis))


@pytest.mark.parametrize(('key', 'value'), [('tau', 0), ('stiffness', -1), ('contraction', 1), ('dt', -1)])
def test_invalid_parameters(dtype, key, value):
    case = _case(dtype)
    case[key] = dtype(value) if key == 'dt' else np.array([value], dtype)
    with pytest.raises(ValueError):
        fem_active_fiber(**case)


REFERENCE = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -2], [2, 1, 3]], np.float32)
TETS = np.array([[0, 1, 2, 3], [1, 2, 0, 4]])
CASES = [('switch', 1), ('zero', 7), ('saturation', 7), ('rotation', 7), ('shared', 7),
         ('reset', 7), ('invalid', 7), ('tail', 129), ('hold', 1), ('slack', 7)]


def _frame(count):
    ramp = np.linspace(0, 1, count, dtype=np.float32)
    current = np.repeat(REFERENCE[None], count, axis=0)
    current[:, 1, 0] += 0.25 * ramp
    current[:, 1, 1] = 0.125
    current[:, 4, 0] = -0.375
    return dict(current=current, direction=np.array([[1, 2, 1], [-2, 1, 3]], np.float32),
                stiffness=np.array([2, 3], np.float32), contraction=np.array([0.25, 0.5], np.float32),
                tau=np.array([1, 0.5], np.float32), ctrl=np.column_stack((ramp, 1 - ramp)),
                activation=np.full((count, 2), 0.25, np.float32), dt=np.log(2),
                fixed=np.array([True, False, True, False, False, True]), enabled=np.ones((count, 2), bool),
                reset=np.zeros((count, 2), bool))


def _frames(case, count):
    data = _frame(count)
    if case == 'switch':
        data['activation'].fill(0)
        data['ctrl'].fill(1)
        yield data
        data['ctrl'].fill(0)
    elif case == 'zero':
        data['ctrl'].fill(0)
        data['activation'].fill(1)
        data['enabled'][::2, 1] = False
    elif case == 'saturation':
        data['dt'] = 1000
        data['ctrl'][:] = [-4, 8]
        data['activation'][:] = [1.5, -0.5]
    elif case == 'rotation':
        data['current'] = data['current'] @ np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], np.float32)
        yield data
        data['direction'][:] = [[0, 3, 0], [2, 0, -1]]
    elif case == 'shared':
        data['fixed'] = np.arange(count)[:, None] % 2 == np.arange(len(REFERENCE)) % 2
    elif case == 'reset':
        yield data
        data['reset'][::2, 0] = True
        data['reset'][1::2, 1] = True
        data['enabled'][2, 0] = False
    elif case == 'invalid':
        data['direction'][0] = 0
        data['activation'][1, 1] = np.nan
        data['ctrl'][2, 1] = np.inf
        data['current'][3, 4, 2] = 1
        data['current'][4, 4, 0] = np.nan
        data['current'][5, 4, 1] = np.inf
    elif case == 'tail':
        data['activation'][-1, 1] = np.nan
        data['reset'] = np.arange(count) == 128
        data['ctrl'][-1] = [0.85, 0.75]
        data['enabled'][127] = False
    elif case == 'hold':
        data['dt'] = 0
    elif case == 'slack':
        data['current'] *= 0.25
    yield data


def _kernel_check(result, expected, fixed):
    worst = (0., '', ())
    np.testing.assert_array_equal(result.active, expected.active, strict=True)
    for name, actual, reference in zip(expected._fields[1:], result[1:], expected[1:], strict=True):
        assert actual.shape == reference.shape and actual.dtype == reference.dtype == np.float32
        assert np.isfinite(actual).all() and np.isfinite(reference).all()
        if name not in ('nodal_force', 'reaction'):
            np.testing.assert_array_equal(actual[~expected.active], reference[~expected.active])
        target = reference.astype(np.float64)
        ratio = np.abs(actual - target) / ((1 + np.abs(target)) * (16 * np.finfo(np.float32).eps))
        where = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, where, actual[where], target[where], ratio.max())
        worst = max(worst, (float(ratio.max()), name, tuple(map(int, where))))
    free = ~np.broadcast_to(fixed, result.reaction.shape[:2])
    np.testing.assert_array_equal(result.reaction[free], 0)
    np.testing.assert_array_equal(result.reaction[~free], -result.nodal_force[~free])
    if result.nodal_force.shape[1] == len(REFERENCE):
        np.testing.assert_array_equal(result.nodal_force[:, 5], 0)


def _exercise(case, count, compiler=None, folder=None):
    from neuron_sim.fem.material.fem_active_fiber import kernel as fem
    from neuron_sim.runtime.conv import CAPACITY
    from tests.support.kernel_contract_checks import simulator_only

    program = fem.build(REFERENCE, TETS)
    assert 0 < program.sbuf_peak <= CAPACITY
    batches = 0

    def launch(*args):
        nonlocal batches
        artifact = folder / str(batches)
        artifact.mkdir()
        neff, output = compiler['compile_trn2'](program.function, *args, artifacts_dir=str(artifact),
                                                simulate_compiled=True)
        counts = compiler['instruction_counts'](artifact)
        assert Path(neff).stat().st_size and counts['TENSOR_TENSOR'] > 0
        batches += 1
        return output

    for step, data in enumerate(_frames(case, count)):
        if not step:
            host_history = data['activation'].copy()
            device_history = host_history.copy()
        expected = numpy_ref(REFERENCE, TETS, **(data | {'activation': host_history}))
        inputs = data | {'activation': device_history}
        if compiler is None:
            with simulator_only():
                result = program.run(**inputs)
        else:
            result = program.run(**inputs, launch=launch)
            assert batches == (step + 1) * ((count + 127) // 128)
        _kernel_check(result, expected, data['fixed'])
        if case == 'switch':
            assert np.all(result.active_work > 0) if step == 0 else np.all(result.active_work < 0)
        if case in ('hold', 'slack'):
            np.testing.assert_array_equal(result.active_work, 0)
        if case == 'slack':
            for field in result[5:]:
                np.testing.assert_array_equal(field, 0)
        if case == 'saturation':
            np.testing.assert_array_equal(result.activation, expected.activation)
        host_history, device_history = expected.activation, result.activation


@pytest.mark.simulator
@pytest.mark.parametrize(('case', 'count'), CASES)
def test_nki(case, count):
    _exercise(case, count)


@pytest.mark.simulator
def test_nki_axial():
    from neuron_sim.fem.material.fem_active_fiber import kernel as fem
    from tests.support.kernel_contract_checks import simulator_only

    reference = REFERENCE[:4]
    current = np.repeat(reference[None], 3, axis=0)
    current[:, 1, 0] = [0.5, 0.75, 1]
    args = (reference, TETS[:1], current, np.array([[2, 0, 0]], np.float32), np.array([6], np.float32),
            np.array([0.5], np.float32), np.ones(1, np.float32), np.ones((3, 1), np.float32),
            np.zeros((3, 1), np.float32), np.log(2), [True, True, False, False])
    with simulator_only():
        result = fem.fem_active_fiber(*args)
    _kernel_check(result, numpy_ref(*args), args[-1])
    np.testing.assert_array_equal(result.nodal_force[:2], 0)
    np.testing.assert_allclose(result.nodal_force[2, :2, 0], [4 / 9, -4 / 9], rtol=16 * np.finfo(np.float32).eps)


@pytest.mark.compiled
@pytest.mark.parametrize(('case', 'count'), CASES)
def test_trn2(case, count, tmp_path, monkeypatch):
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    _exercise(case, count, compiled.namespace(), tmp_path)


@pytest.mark.simulator
def test_nki_wrong_axis(monkeypatch):
    from neuron_sim.fem.material.fem_active_fiber import kernel as fem
    from neuron_sim.primitives.vector_math.kernel import _join

    original = fem._axis

    def swapped(cx, direction):
        wrong = _join(cx, direction.cols(1), direction.cols(0), direction.cols(2))
        return original(cx, wrong)

    monkeypatch.setattr(fem, '_axis', swapped)
    with pytest.raises(AssertionError, match='active_map'):
        _exercise('shared', 7)
