"""Independent moving-frame differentiation and dense screw projection.

Raw pair inputs, float32 reference and closed-form screw checks.

Run the lowered trn2 program with the same dynamic screw ports.
"""

from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.constraint.maximal.maximal_screw.reference import run
from tests.support import compiled as compiled_support


def _inputs(dtype, count=7):
    rng = np.random.default_rng(15023)
    shape = (count, 2, 3)
    quat = rng.uniform(-0.16, 0.16, (*shape[:2], 4))
    quat[..., 0] = 1
    quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
    basis = rng.normal(scale=0.2, size=(*shape, 3))
    arrays = dict(xpos=rng.uniform(-0.4, 0.4, shape), xquat=quat,
                  local_anchor=rng.uniform(-0.25, 0.25, shape),
                  local_axis=rng.uniform(-0.15, 0.15, shape) + [0, 0, 1],
                  lead=rng.uniform(-2, 2, count), reference=rng.uniform(-1, 1, count),
                  previous_angle=rng.uniform(-1, 1, count), velocity=rng.uniform(-1, 1, shape),
                  omega=rng.uniform(-1, 1, shape), inv_mass=rng.uniform(0.6, 1.4, shape[:2]),
                  inv_inertia=basis @ basis.swapaxes(-1, -2) + np.eye(3),
                  beta=rng.uniform(0, 0.1, count), dt=rng.uniform(0.05, 0.1, count))
    return {name: value.astype(dtype) for name, value in arrays.items()} | {'valid': np.ones(count, bool)}


def _frame(axis, quat, anchor):
    direction = axis / np.linalg.norm(axis)
    seed = np.eye(3)[1 if abs(direction[1]) < 0.5 else 2]
    second = np.cross(direction, seed)
    second /= np.linalg.norm(second)
    result = np.empty((4, 3))
    for target, vector in zip(result, (np.cross(second, direction), second, direction, anchor), strict=True):
        mujoco.mju_rotVecQuat(target, vector, quat)
    return result


def _reference(xpos, xquat, local_anchor, local_axis, lead, reference, previous_angle, velocity, omega,
               inv_inertia, inv_mass, beta, dt, valid):
    frames = np.stack([_frame(*args) for args in zip(local_axis, xquat, local_anchor, strict=True)])
    first, second, axes, arms = frames.transpose(1, 0, 2)
    anchors = xpos + arms
    delta = anchors[1] - anchors[0]
    transverse = frames[0, :2]
    sine = second[0] @ first[1] - first[0] @ second[1]
    cosine = first[0] @ first[1] + second[0] @ second[1]
    raw = np.arctan2(sine, cosine)
    angle = previous_angle + np.pi - (previous_angle - raw + np.pi) % (2 * np.pi)
    displacement = axes[0] @ delta
    error = np.r_[transverse @ delta, transverse @ axes[1], displacement - lead * ((angle - reference) / (2 * np.pi))]
    jac = np.empty((5, 12))
    for column, unit in enumerate(np.eye(12)):
        linear, spin = unit.reshape(2, 2, 3).transpose(1, 0, 2)
        rates = np.cross(spin[:, None], frames)
        points = linear + rates[:, 3]
        change = points[1] - points[0]
        products = rates[0, :2] @ frames[1, :2].T + transverse @ rates[1, :2].T
        dsine = products[1, 0] - products[0, 1]
        angular = (cosine * dsine - sine * np.trace(products)) / (sine**2 + cosine**2)
        jac[:2, column] = rates[0, :2] @ delta + transverse @ change
        jac[2:4, column] = rates[0, :2] @ axes[1] + transverse @ rates[1, 2]
        jac[4, column] = rates[0, 2] @ delta + axes[0] @ change - lead * angular / (2 * np.pi)
    inverse = np.zeros((12, 12))
    for body, start in enumerate((0, 6)):
        inverse[start:start + 3, start:start + 3] = inv_mass[body] * np.eye(3)
        inverse[start + 3:start + 6, start + 3:start + 6] = inv_inertia[body]
    twist = np.hstack((velocity, omega)).ravel()
    relative = jac @ twist
    response = jac @ inverse @ jac.T
    inactive = not valid or np.linalg.matrix_rank(response) < 5
    bias = np.zeros(5) if inactive else beta * error / dt
    impulse = np.zeros(5) if inactive else np.linalg.solve(response, -relative - bias)
    updated = (twist + inverse @ jac.T @ impulse).reshape(2, 6)
    return (anchors, axes, displacement, angle, error, relative, bias, response, impulse,
            updated[:, :3], updated[:, 3:], inactive)


def _close(actual, expected):
    expected = np.asarray(expected, np.float64)
    ratio = np.abs(actual.astype(np.float64) - expected) / (1 + np.abs(expected))
    assert np.max(ratio) <= 16 * np.finfo(actual.dtype).eps, np.max(ratio)


def _check(inputs):
    before = {name: value.copy() for name, value in inputs.items()}
    rows = [_reference(**{name: value[index].astype(np.float64) for name, value in inputs.items()})
            for index in range(len(inputs['valid']))]
    result = run(**inputs)
    for name, value in inputs.items():
        np.testing.assert_array_equal(value, before[name])
    columns = list(zip(*rows, strict=True))
    for actual, expected in zip(result[:-1], columns[:-1], strict=True):
        assert actual.dtype == inputs['xpos'].dtype
        assert actual.shape == np.shape(expected)
        _close(actual, expected)
    assert result.no_response.dtype == np.bool_
    np.testing.assert_array_equal(result.no_response, columns[-1])
    return result


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('count', [1, 7, 129])
def test_dense_offset_pairs(dtype, count):
    result = _check(_inputs(dtype, count))
    assert not result.no_response.any()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('fixed', [0, 1])
def test_prescribed_end(dtype, fixed):
    inputs = _inputs(dtype)
    inputs['inv_mass'][:, fixed] = 0
    inputs['inv_inertia'][:, fixed] = 0
    inputs['omega'][0, fixed, 0] = -0.0
    result = _check(inputs)
    for name in ('velocity', 'omega'):
        assert getattr(result, name)[:, fixed].tobytes() == inputs[name][:, fixed].tobytes()


def _aligned(dtype):
    inputs = _inputs(dtype, 1)
    for name in ('xpos', 'local_anchor', 'velocity', 'omega', 'reference', 'previous_angle'):
        inputs[name].fill(0)
    inputs['xquat'][:] = [1, 0, 0, 0]
    inputs['local_axis'][:] = [0, 0, 2]
    inputs['inv_mass'].fill(1)
    inputs['inv_inertia'][:] = np.eye(3)
    return inputs


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('pitch', [-0.5, 0, 0.5])
def test_free_screw(dtype, pitch):
    inputs = _aligned(dtype)
    inputs['lead'][:] = 2 * np.pi * pitch
    inputs['reference'][:] = -0.5
    inputs['xpos'][0, 1, 2] = pitch * 0.5
    inputs['local_anchor'][:] = [0.25, -0.5, 0]
    inputs['omega'][0, 1, 2] = 2
    inputs['velocity'][0, 1] = [-1, -0.5, 2 * pitch]
    result = _check(inputs)
    for field in (result.error, result.relative_velocity, result.impulse):
        _close(field, 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('pitch', [-0.5, 0, 0.5])
def test_axial_drive(dtype, pitch):
    inputs = _aligned(dtype)
    inputs['lead'][:] = 2 * np.pi * pitch
    inputs['velocity'][0, 1, 2] = 1
    result = _check(inputs)
    reaction = -1 / (2 * (1 + pitch**2))
    _close(result.impulse[:, 4], reaction)
    _close(result.omega[0, :, 2], [pitch * reaction, -pitch * reaction])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_cross_block(dtype):
    inputs = _aligned(dtype)
    inputs['lead'][:] = np.pi
    inputs['local_anchor'][:] = [0.5, 0, 0]
    inputs['velocity'][0, 1, 2] = 1
    result = _check(inputs)
    _close(result.response[0, 4], [-0.5, 0, 0, 1, 3])
    assert result.impulse[0, 0] != 0 and result.impulse[0, 3] != 0


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('direction', [-1, 1])
def test_turn_history(dtype, direction):
    inputs = _aligned(dtype)
    inputs['lead'][:] = -0.75
    inputs['reference'][:] = direction * 2 * np.pi
    inputs['previous_angle'][:] = direction * (3 * np.pi - 0.1)
    for step, sign in [(0.1, 1), (0.3, -1)]:
        angle = direction * (3 * np.pi + step)
        inputs['xquat'][0, 1] = sign * np.array([np.cos(angle / 2), 0, 0, np.sin(angle / 2)])
        result = _check(inputs)
        _close(result.angle, angle)
        _close(result.error[:, 4], 0.75 * direction * (np.pi + step) / (2 * np.pi))
        inputs['previous_angle'] = result.angle


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_common_rigid_motion(dtype):
    inputs = _inputs(dtype)
    inputs['beta'].fill(0)
    inputs['omega'][:, 1] = inputs['omega'][:, 0]
    inputs['velocity'] = inputs['velocity'][:, :1] + np.cross(inputs['omega'], inputs['xpos'])
    result = _check(inputs)
    _close(result.relative_velocity, 0)
    _close(result.impulse, 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_mixed_rank_and_disabled(dtype):
    inputs = _inputs(dtype)
    inputs['valid'][1] = False
    inputs['dt'][1] = 0
    inputs['velocity'][1, 0, 2] = -0.0
    inputs['inv_mass'][2:4] = 0
    inputs['inv_inertia'][2] = 0
    inputs['inv_inertia'][3, 1] = 0
    inputs['inv_inertia'][4] = 0
    inputs['inv_inertia'][5] = np.diag([0, 1, 0])
    with np.errstate(all='raise'):
        result = _check(inputs)
    np.testing.assert_array_equal(result.no_response, [False, True, True, True, True, True, False])
    _unchanged(result, inputs)


def _unchanged(result, inputs):
    mask = result.no_response
    np.testing.assert_array_equal(result.impulse[mask], 0)
    np.testing.assert_array_equal(result.bias[mask], 0)
    for name in ('velocity', 'omega'):
        assert getattr(result, name)[mask].tobytes() == inputs[name][mask].tobytes()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('rank', [1, 2, 3])
def test_only_one_rotating_end(dtype, rank):
    inputs = _inputs(dtype, 129)
    inputs['inv_mass'].fill(0)
    basis = np.random.default_rng(15).normal(size=(129, 3, rank)).astype(dtype)
    inputs['inv_inertia'][:, 0] = basis @ basis.swapaxes(1, 2)
    inputs['inv_inertia'][:, 1] = 0
    result = run(**inputs)
    assert result.no_response.all()
    _unchanged(result, inputs)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('axis', [[0, 0, 0], [0, 0, -1], [1, 0, 0]])
def test_invalid_chart(dtype, axis):
    inputs = _aligned(dtype)
    inputs['local_axis'][0, 1] = axis
    inputs['omega'][0, 1] = [1, 2, 3]
    with np.errstate(all='raise'):
        result = run(**inputs)
    assert result.no_response.all()
    _unchanged(result, inputs)


CASES = ('positive', 'negative', 'zero', 'free_positive', 'free_negative', 'cross', 'fixed_first', 'fixed_second',
         'reversed', 'tilted', 'multiple_turns', 'negative_turns', 'tie', 'disabled', 'zero_axis', 'opposite',
         'perpendicular', 'no_mass', 'rank_one', 'rank_two', 'singular', 'below_cutoff', 'above_cutoff',
         'nonfinite_disabled', 'nonfinite_speed', 'nonfinite_bias', 'oblique_rank', 'tail')


def mixed():
    data = _inputs(np.float32, 129)
    baseline = _aligned(np.float32)
    for name, array in data.items():
        array[:len(CASES)] = baseline[name][0]
    data['velocity'][:len(CASES), 1, 2] = 1
    data['lead'][:len(CASES)] = np.pi
    data['lead'][1:3] = [-np.pi, 0]
    for index, pitch in ((3, 0.5), (4, -0.5)):
        data['lead'][index] = 2 * np.pi * pitch
        data['reference'][index] = -0.5
        data['xpos'][index, 1, 2] = 0.5 * pitch
        data['local_anchor'][index] = [0.25, -0.5, 0]
        data['omega'][index, 1, 2] = 2
        data['velocity'][index, 1] = [-1, -0.5, 2 * pitch]
    data['local_anchor'][5] = [0.5, 0, 0]
    for index, side in ((6, 0), (7, 1)):
        data['inv_mass'][index, side] = 0
        data['inv_inertia'][index, side] = 0
        data['velocity'][index, side] = [-0., 0.5, 0.125]
        data['omega'][index, side] = [0.25, -0., 0.75]
    data['local_axis'][8] = [0, 0, -2]
    data['local_axis'][9] = [[0.1, 2, 0.3], [-0.2, 1, 0.1]]
    data['inv_inertia'][9, 1] = [[2, 0.25, 0], [0.25, 1, 0], [0, 0, 0.5]]
    for index, direction in ((10, 1), (11, -1)):
        angle = direction * (3 * np.pi + 0.2)
        data['xquat'][index, 1] = [np.cos(angle / 2), 0, 0, np.sin(angle / 2)]
        data['reference'][index] = direction * 2 * np.pi
        data['previous_angle'][index] = direction * (3 * np.pi - 0.1)
    data['previous_angle'][12] = np.pi
    data['valid'][13] = False
    data['dt'][13] = 0
    data['velocity'][13, 0, 1] = -0.
    data['local_axis'][14:17, 1] = [[0, 0, 0], [0, 0, -1], [1, 0, 0]]
    data['inv_mass'][17] = 0
    data['inv_inertia'][17:20, 1] = 0
    data['inv_inertia'][18, 0] = np.diag([1, 0, 0])
    data['inv_inertia'][19, 0] = np.diag([1, 1, 0])
    data['inv_inertia'][20] = np.diag([1, 0, 1])
    data['inv_inertia'][21] = np.diag([1, 5e-7, 1])
    data['inv_inertia'][22] = np.diag([1, 5e-5, 1])
    data['valid'][23:25] = False
    data['dt'][23] = np.nan
    data['beta'][23] = np.inf
    data['velocity'][24, 1] = [np.nan, np.inf, -np.inf]
    data['beta'][25] = np.nan
    first = np.array([0.25, 0, 1])
    second = np.array([1, 1, -0.25])
    data['inv_inertia'][26, 0] = np.outer(first, first) / (first @ first) + 4.5e-7 * np.outer(second, second) / (
        second @ second)
    data['inv_inertia'][26, 1] = 0
    data['inv_mass'][26] = 0.015
    data['lead'][26] = 0
    data['velocity'][26] = 0
    data['lead'][-1] = -2.75
    data['reference'][-1] = 1.5
    return data


def evaluate(kernel, data, launch):
    count = len(data['valid'])
    with np.errstate(invalid='ignore'):
        expected = run(**data)
    assert kernel.writes == expected._fields
    batches = kernel.batches(SimpleNamespace(nenv=count, **data))
    outputs = [launch(*args) for args in batches]
    assert len(outputs) == (count + 128 * kernel.G - 1) // (128 * kernel.G)
    actual = {}
    for name, chunks, reference in zip(kernel.writes, zip(*outputs, strict=True), expected, strict=True):
        dtype = np.int32 if name == 'no_response' else np.float32
        for tile in chunks:
            assert tile.dtype == dtype and tile.shape[:2] == (128, kernel.G)
        actual[name] = np.concatenate(chunks).reshape(-1, *reference.shape[1:])[:count]
    return data, expected, actual


def check(result, selection=slice(None)):
    data, expected, outputs = result
    missing = expected.no_response[selection]
    np.testing.assert_array_equal(outputs['no_response'][selection], missing.astype(np.int32), strict=True)
    peak = 0.
    for name in expected._fields[:-1]:
        actual = outputs[name][selection]
        target = getattr(expected, name)[selection]
        assert actual.dtype == target.dtype == np.float32
        finite = np.isfinite(target)
        np.testing.assert_array_equal(np.isfinite(actual), finite)
        np.testing.assert_array_equal(actual[~finite], target[~finite])
        ref = target[finite].astype(np.float64)
        ratio = abs(actual[finite] - ref) / ((1 + abs(ref)) * 16 * np.finfo(np.float32).eps)
        peak = max(peak, ratio.max(initial=0.))
        assert peak <= 1., (name, peak)
        if name in ('velocity', 'omega'):
            fixed = data['inv_mass'] == 0 if name == 'velocity' else ~data['inv_inertia'].any(axis=(2, 3))
            unchanged = missing[:, None] | fixed[selection]
            assert actual[unchanged].tobytes() == data[name][selection][unchanged].tobytes()
        if name in ('bias', 'impulse'):
            np.testing.assert_array_equal(actual[missing], 0.)
            assert actual[missing].tobytes() == target[missing].tobytes()


def check_case(result, case):
    index = len(result[0]['valid']) - 1 if case == 'tail' else CASES.index(case)
    check(result, slice(index, index + 1))
    actual = result[2]
    if case in ('positive', 'negative', 'zero'):
        pitch = {'positive': 0.5, 'negative': -0.5, 'zero': 0.}[case]
        reaction = -0.5 / (1 + pitch**2)
        assert abs(actual['impulse'][index, 4] - reaction) <= 16 * np.finfo(np.float32).eps
        assert abs(actual['omega'][index, 0, 2] - pitch * reaction) <= 16 * np.finfo(np.float32).eps
    if case.startswith('free'):
        for name in ('error', 'relative_velocity', 'impulse'):
            assert abs(actual[name][index]).max() <= 16 * np.finfo(np.float32).eps
    if case == 'cross':
        expected = np.array([-0.5, 0, 0, 1, 3])
        ratio = abs(actual['response'][index, 4] - expected) / (1 + abs(expected))
        assert ratio.max() <= 16 * np.finfo(np.float32).eps
        assert actual['impulse'][index, 0] != 0 and actual['impulse'][index, 3] != 0
    if case == 'tie':
        assert actual['angle'][index] == np.float32(2 * np.pi)


@pytest.fixture(scope='module')
def simulated():
    from neuron_sim.constraint.maximal.maximal_screw import kernel as maximal_screw

    kernel = maximal_screw.build()
    return evaluate(kernel, mixed(), kernel.simulate_batch)


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_screw(simulated, case):
    check_case(simulated, case)


@pytest.mark.simulator
def test_mixed_batch(simulated):
    check(simulated)


@pytest.mark.simulator
@pytest.mark.parametrize(('count', 'group'), [(1, 1), (7, 1), (129, 1), (257, 2)])
def test_dense(count, group):
    from neuron_sim.constraint.maximal.maximal_screw import kernel as maximal_screw

    kernel = maximal_screw.build(G=group)
    check(evaluate(kernel, _inputs(np.float32, count), kernel.simulate_batch))


def rotating_only():
    data = _inputs(np.float32, 129)
    data['inv_mass'].fill(0)
    data['inv_inertia'][:, 1] = 0
    rng = np.random.default_rng(15)
    for rank in (1, 2, 3):
        basis = rng.normal(size=(43, 3, rank)).astype(np.float32)
        data['inv_inertia'][rank - 1::3, 0] = basis @ basis.swapaxes(1, 2)
    return data


@pytest.mark.simulator
def test_one_rotating_end():
    from neuron_sim.constraint.maximal.maximal_screw import kernel as maximal_screw

    kernel = maximal_screw.build()
    result = evaluate(kernel, rotating_only(), kernel.simulate_batch)
    check(result)
    assert result[2]['no_response'].all()


def history(run_frame):
    data = {name: np.repeat(value, 2, axis=0) for name, value in _aligned(np.float32).items()}
    directions = np.array([-1., 1.])
    data['lead'][:] = directions * 0.75
    data['reference'][:] = directions * 2 * np.pi
    data['previous_angle'][:] = directions * (3 * np.pi - 0.25)
    for step in (-0.1, 0.1, 0.3):
        angle = directions * (3 * np.pi + step)
        data['xquat'][:, 1, 0] = np.cos(angle / 2)
        data['xquat'][:, 1, 3] = np.sin(angle / 2)
        result = run_frame(data)
        check(result)
        actual = result[2]['angle']
        assert (abs(actual - angle) / (1 + abs(angle))).max() <= 16 * np.finfo(np.float32).eps
        data['previous_angle'] = actual


@pytest.mark.simulator
def test_history():
    from neuron_sim.constraint.maximal.maximal_screw import kernel as maximal_screw

    kernel = maximal_screw.build()
    history(lambda data: evaluate(kernel, data, kernel.simulate_batch))


@pytest.fixture(scope='module')
def compiled(tmp_path_factory):
    from neuron_sim.constraint.maximal.maximal_screw.kernel import build

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        patch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        patch.setenv('NKI_LNC1_SHARED_HBM', '0')
        compile_trn2 = compiled_support.namespace()['compile_trn2']
        kernel = build()

        def launch(*args):
            folder = tmp_path_factory.mktemp('screw')
            neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
            assert neff and Path(neff).stat().st_size > 0
            assert outputs is not None and len(outputs) == len(kernel.writes)
            stats = (folder / 'sg00' / 'instruction_stats.txt').read_text()
            assert 'TENSOR_TENSOR' in stats and 'TENSOR_REDUCE' in stats
            return outputs

        yield lambda data: evaluate(kernel, data, launch)


@pytest.fixture(scope='module')
def pairs(compiled):
    return compiled(mixed())


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_compiled_screw(pairs, case):
    check_case(pairs, case)


@pytest.mark.compiled
def test_compiled_mixed_batch(pairs):
    check(pairs)


@pytest.mark.compiled
@pytest.mark.parametrize('count', [1, 7, 129])
def test_compiled_dense(compiled, count):
    check(compiled(_inputs(np.float32, count)))


@pytest.mark.compiled
def test_compiled_one_rotating_end(compiled):
    result = compiled(rotating_only())
    check(result)
    assert result[2]['no_response'].all()


@pytest.mark.compiled
def test_compiled_history(compiled):
    history(compiled)
