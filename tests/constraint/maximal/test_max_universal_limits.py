"""Independent dense row solves and C pose integration for bounded universal joints.

The same pair ports and assertions at both simulation levels.
"""

import subprocess
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.constraint.maximal.maximal_universal_joint import reference as maximal_universal_joint
from neuron_sim.constraint.maximal.max_universal_limits.reference import run
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


def _matrix(quat):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, quat)
    return matrix.reshape(3, 3)


def _turn(quat, axis, angle):
    mujoco.mju_quatIntegrate(quat, np.eye(3)[axis], angle)


def _reference_pair(dtype, count=1):
    shape = (count, 2, 3)
    return dict(xpos=np.zeros(shape, dtype), xquat=np.tile(np.array([1, 0, 0, 0], dtype), (count, 2, 1)),
                velocity=np.zeros(shape, dtype), omega=np.zeros(shape, dtype), local_anchor=np.zeros(shape, dtype),
                local_axis=np.tile(np.eye(3, dtype=dtype)[:2], (count, 1, 1)), inv_mass=np.ones(shape[:2], dtype),
                inv_inertia=np.tile(np.eye(3, dtype=dtype), (count, 2, 1, 1)), reference=np.zeros(shape[:2], dtype),
                limits=np.tile(np.array([-.4, .4], dtype), (count, 2, 1)), beta=np.full(count, .125, dtype),
                dt=np.full(count, .125, dtype), valid=np.ones(count, bool))


def _reference_check(actual, expected, dtype):
    assert actual.dtype == dtype
    assert np.isfinite(actual).all()
    error = np.abs(actual.astype(float) - expected)
    ratio = np.max(error / ((1 + np.abs(expected)) * 16 * np.finfo(dtype).eps))
    assert ratio <= 1, (ratio, np.unravel_index(error.argmax(), error.shape))
    return ratio


def _dense(data, index, iterations):
    inputs = {key: value[index].astype(float) for key, value in data.items()}
    quat = inputs['xquat']
    frame = np.array([_matrix(body) for body in quat])
    relative = frame[0].T @ frame[1]
    angle = np.array([np.arctan2(relative[2, 1], relative[1, 1]),
                      np.arctan2(relative[0, 2], relative[0, 0])])
    angle += 2 * np.pi * np.rint((inputs['reference'] - angle) / (2 * np.pi))
    first, second = frame[0, :, 0], frame[1, :, 1]
    basis = np.column_stack((first, second, np.cross(first, second)))
    arm = np.array([matrix @ anchor for matrix, anchor in zip(frame, inputs['local_anchor'], strict=True)])
    position = inputs['xpos']
    displacement = np.diff(position + arm, axis=0)[0]
    gain = inputs['beta'] / inputs['dt']
    target = -gain * np.r_[displacement, first @ second]
    jac = np.empty((6, 12))
    for column, unit in enumerate(np.eye(12)):
        vel0, spin0, vel1, spin1 = unit.reshape(4, 3)
        jac[:3, column] = vel1 + np.cross(spin1, arm[1]) - vel0 - np.cross(spin0, arm[0])
        jac[3, column] = np.cross(spin0, first) @ second + first @ np.cross(spin1, second)
        jac[4:, column] = np.linalg.solve(basis, spin1 - spin0)[:2]
    inverse = np.zeros((12, 12))
    for end, start in enumerate((0, 6)):
        inverse[start:start + 3, start:start + 3] = np.eye(3) * inputs['inv_mass'][end]
        inverse[start + 3:start + 6, start + 3:start + 6] = inputs['inv_inertia'][end]
    twist = np.column_stack((inputs['velocity'], inputs['omega'])).ravel()
    speed = jac @ twist
    response = jac @ inverse @ jac.T
    depth = (inputs['limits'] - angle[:, None]) * [1, -1]
    active = depth >= 0
    bias = gain * np.maximum(0, depth)
    impulse = np.zeros((2, 2))
    total = np.zeros(6)
    for _ in range(iterations):
        for axis, side in np.argwhere(active):
            sign = 1 - 2 * side
            rows = [0, 1, 2, 3, 4 + axis]
            rhs = np.r_[target, sign * bias[axis, side]] - speed[rows] - response[rows] @ total
            increment = np.linalg.solve(response[np.ix_(rows, rows)], rhs)[-1]
            impulse[axis, side] = max(0, impulse[axis, side] + sign * increment)
            total[4 + axis] = impulse[axis, 0] - impulse[axis, 1]
    total[:4] = np.linalg.solve(response[:4, :4], target - speed[:4] - response[:4, 4:] @ total[4:])
    updated = (twist + inverse @ jac.T @ total).reshape(2, 6)
    for end in range(2):
        if inputs['inv_mass'][end]:
            position[end] += inputs['dt'] * updated[end, :3]
            mujoco.mju_quatIntegrate(quat[end], frame[end].T @ updated[end, 3:], inputs['dt'])
    state = dict(coordinate=angle, speed=speed[4:], active=active, bias=bias, impulse=impulse,
                 joint_impulse=total[:4], velocity=updated[:, :3], omega=updated[:, 3:], xpos=position, xquat=quat)
    return state, response


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('count,iterations', [(1, 1), (7, 2), (129, 8)])
def test_eccentric_dense(dtype, count, iterations):
    rng = np.random.default_rng(30011)
    data = _reference_pair(dtype, count)
    for key in ('velocity', 'omega', 'local_anchor', 'xpos'):
        data[key][:] = rng.uniform(-.35, .35, data[key].shape)
    data['inv_mass'][:] = rng.uniform(.6, 1.4, (count, 2))
    for index in range(count):
        base = rng.normal(size=4)
        base /= np.linalg.norm(base)
        other = base.copy()
        _turn(other, 0, [.7, -.65, .2][index % 3])
        _turn(other, 2, rng.uniform(-.25, .25))
        _turn(other, 1, [-.8, .15, .6, -.2][index % 4])
        data['xquat'][index] = base, other
        for end, quat in enumerate((base, other)):
            matrix = _matrix(quat)
            data['inv_inertia'][index, end] = matrix @ np.diag([.65, 1.1, 1.5]) @ matrix.T
        if index % 5 in (1, 2):
            fixed = index % 5 - 1
            data['inv_mass'][index, fixed] = 0
            data['inv_inertia'][index, fixed] = 0
    if count == 129:
        data['xquat'][-1] = [1, 0, 0, 0]
        data['limits'][-1, 0] = 0
    expected, matrices = zip(*(_dense(data, index, iterations) for index in range(count)), strict=True)
    before = {key: value.copy() for key, value in data.items()}
    result = run(**data, iterations=iterations)
    assert not result.no_response.any()
    ratios = {}
    for key in expected[0]:
        reference = np.array([item[key] for item in expected])
        if key == 'active':
            np.testing.assert_array_equal(result.active, reference)
        else:
            ratios[key] = _reference_check(getattr(result, key), reference, dtype)
    for key in data:
        np.testing.assert_array_equal(data[key], before[key])
    fixed = data['inv_mass'] == 0
    for key in ('xpos', 'xquat', 'velocity', 'omega'):
        np.testing.assert_array_equal(getattr(result, key)[fixed], data[key][fixed])
    if dtype == np.float32:
        bound = 16 * np.finfo(dtype).eps * (np.abs(data['limits']) + 1)
        distance = np.array([item['coordinate'] for item in expected])[..., None] - data['limits']
        threshold = np.count_nonzero(np.abs(distance) < bound)
        spectrum = np.linalg.eigvalsh(matrices)
        near = np.flatnonzero(spectrum[:, 0] < 64 * 6 * np.finfo(dtype).eps * spectrum[:, -1])
        assert threshold <= .01 * distance.size and len(near) <= .02 * count


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('axis,side', [(0, 0), (0, 1), (1, 0), (1, 1)])
@pytest.mark.parametrize('release', [False, True])
def test_one_side(dtype, axis, side, release):
    data = _reference_pair(dtype)
    inward = 1 - 2 * side
    data['limits'][0, axis] = [.25, 1] if side == 0 else [-1, -.25]
    data['omega'][0, 1, axis] = inward if release else -inward
    result = run(**data)
    expected = np.zeros((1, 2, 2))
    expected[0, axis, side] = 1
    np.testing.assert_array_equal(result.active, expected.astype(bool))
    np.testing.assert_array_equal(result.bias, expected * .25)
    np.testing.assert_array_equal(result.impulse, expected * (0 if release else .625))
    spin = data['omega'].copy()
    if not release:
        spin[0, :, axis] += np.array([-.625, .625]) * inward
    np.testing.assert_array_equal(result.omega, spin)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_two_turns_and_fixed_support(dtype):
    data = _reference_pair(dtype)
    data['inv_mass'][0, 0] = data['inv_inertia'][0, 0] = 0
    data['omega'][0, 0] = [.25, -.5, .75]
    data['velocity'][0, 0] = [1, 2, 3]
    data['reference'][0] = [6, -6]
    data['limits'][0] = [[5, 6], [-6, -5]]
    data['local_axis'] *= np.array([[2], [3]], dtype)
    data['xquat'][0, 1] *= -1
    result = run(**data)
    excess = 2 * np.pi - 6
    _reference_check(result.coordinate, np.array([[2 * np.pi, -2 * np.pi]]), dtype)
    _reference_check(result.impulse, np.array([[[0, excess - .25], [0, 0]]]), dtype)
    np.testing.assert_array_equal(result.velocity[0, 1], [1, 2, 3])
    for key in ('velocity', 'omega', 'xpos', 'xquat'):
        np.testing.assert_array_equal(getattr(result, key)[:, 0], data[key][:, 0])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('iterations,expected', [(1, [.25, .875]), (2, [0, 1])])
def test_reference_coupled_release(dtype, iterations, expected):
    data = _reference_pair(dtype)
    data['local_axis'][0] = [[0, 0, 2], [3, 0, 0]]
    data['local_zero'] = np.array([[[0, 1, 0], [0, 1, 0]]], dtype)
    data['inv_mass'][0, 0] = data['inv_inertia'][0, 0] = 0
    data['inv_inertia'][0, 1, 0, 2] = data['inv_inertia'][0, 1, 2, 0] = .5
    data['omega'][0, 1] = [-1, 0, -.25]
    data['beta'][:] = 0
    result = run(**data, iterations=iterations)
    _reference_check(result.coordinate, np.full((1, 2), -np.pi / 2), dtype)
    np.testing.assert_array_equal(result.speed, [[-.25, -1]])
    np.testing.assert_array_equal(result.active, [[[True, False], [True, False]]])
    np.testing.assert_array_equal(result.impulse[0, :, 0], expected)
    np.testing.assert_array_equal(result.impulse[0, :, 1], 0)
    first, second = expected
    np.testing.assert_array_equal(result.omega[0, 1], [-1 + .5 * first + second, 0, -.25 + first + .5 * second])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_reference_no_response(dtype):
    data = _reference_pair(dtype, 7)
    data['velocity'][:] = .25
    data['omega'][:] = -.5
    data['local_zero'] = data['local_axis'][:, ::-1].copy()
    data['local_axis'][0, 1] = [-1, 0, 0]
    data['local_axis'][1, 0] = 0
    data['local_zero'][2, 1] = [0, 1, 0]
    data['valid'][3] = False
    data['dt'][3] = 0
    data['inv_mass'][4] = data['inv_inertia'][4] = 0
    data['inv_inertia'][5] = 0
    data['inv_inertia'][6, :, 0, 0] = 0
    data['limits'][:, 0] = [.2, .6]
    with np.errstate(all='raise'):
        result = run(**data)
    assert result.no_response.all()
    for key in result._fields:
        if key != 'no_response':
            np.testing.assert_array_equal(getattr(result, key), data.get(key, 0))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('key,value', [('iterations', 0), ('dt', 0), ('limits', [1, -1])])
def test_invalid(dtype, key, value):
    data = _reference_pair(dtype)
    data[key] = value
    with pytest.raises(ValueError):
        run(**data)


_EPS = np.finfo(np.float32).eps


@pytest.fixture(params=['nki', 'trn2'])
def launch(request, tmp_path):
    from nki import _config
    if request.param == 'nki':
        return lambda kernel, args: kernel.simulate_batch(*args)
    compile_trn2 = compiled_support.namespace()['compile_trn2']
    work = tmp_path / 'sg00'
    package = Path(find_spec('neuronxcc').origin).parent
    program = None

    def compiled(kernel, args):
        nonlocal program
        if program is None:
            program = kernel
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
                neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(tmp_path),
                                             simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            log = (tmp_path / 'log-neuron-cc.txt').read_text()
            assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
            stats = resources(tmp_path)
            assert 0 < stats['sbuf_bytes_per_partition'] <= kernel.sbuf_peak
            assert stats['instructions']['DMA'] == len(kernel.reads) + len(kernel.writes)
            return outputs
        assert kernel is program
        for name, array in zip(kernel.reads, args, strict=True):
            np.save(work / f'{name}.npy', array)
        paths = [work / f'value_output_{index}-birsim.npy' for index in range(len(kernel.writes))]
        for path in paths:
            path.unlink()
        scheduled, = work.glob('bir_debug.*after-hbm_usage*.json')
        subprocess.run([package / 'starfish/bin/walrus_driver', '-i', scheduled, '--pass=bir_sim',
                        '--enable-birsim=true', '--mem-mode=physical', '--enable-check-outputs=false',
                        '--program-dir', tmp_path, '--act-root-json', package / 'pwp/pwp_bin_trainium/act_info.json',
                        '--dve-root-json', package / 'dve/dve_bin_gen3/dve_info.json'],
                       cwd=work, check=True, timeout=30)
        return tuple(np.load(path) for path in paths)

    return compiled


def _kernel_pair(count):
    shape = (count, 2, 3)
    axes = np.tile(np.eye(3, dtype=np.float32)[:2], (count, 1, 1))
    return dict(xpos=np.zeros(shape, np.float32), xquat=np.tile(np.array([1, 0, 0, 0], np.float32), (count, 2, 1)),
                local_anchor=np.zeros(shape, np.float32), local_axis=axes, local_zero=axes[:, ::-1].copy(),
                velocity=np.zeros(shape, np.float32), omega=np.zeros(shape, np.float32),
                inv_inertia=np.tile(np.eye(3, dtype=np.float32), (count, 2, 1, 1)),
                inv_mass=np.ones((count, 2), np.float32),
                limits=np.tile(np.array([-.4, .4], np.float32), (count, 2, 1)),
                reference=np.zeros((count, 2), np.float32), beta=np.full(count, .125, np.float32),
                dt=np.full(count, .125, np.float32), valid=np.ones(count, bool))


def _kernel_check(launch, kernel, data, iterations=8):
    from neuron_sim.runtime import conv as _conv
    count = len(data['valid'])
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    expected = run(**data, iterations=iterations)
    assert kernel.writes == expected._fields
    batches = [launch(kernel, args) for args in kernel.batches(SimpleNamespace(nenv=count, **data))]
    assert len(batches) == (count + 127) // 128
    fixed = (data['inv_mass'] == 0) & ~(data['inv_inertia'] != 0).any(axis=(-2, -1))
    frozen = fixed | expected.no_response[:, None]
    ratios = {}
    actual = {}
    for name, reference, chunks in zip(kernel.writes, expected, zip(*batches, strict=True), strict=True):
        values = np.concatenate(chunks)
        assert values.shape[:2] == (len(batches) * 128, 1)
        values = values[:count].reshape(reference.shape)
        actual[name] = values
        if reference.dtype == bool:
            assert values.dtype == np.int32
            np.testing.assert_array_equal(values, reference)
            continue
        assert values.dtype == reference.dtype == np.float32
        assert np.isfinite(values).all()
        if name in ('xpos', 'xquat', 'omega', 'velocity'):
            np.testing.assert_array_equal(values[frozen].view(np.uint32), data[name][frozen].view(np.uint32))
        else:
            np.testing.assert_array_equal(values[expected.no_response], 0.)
        ratio = np.abs(values.astype(float) - reference) / (16 * _EPS * (1 + np.abs(reference.astype(float))))
        ratios[name] = float(ratio.max())
        assert ratios[name] <= 1, (name, ratios, np.unravel_index(ratio.argmax(), ratio.shape))
    distance = np.abs(expected.coordinate[..., None] - data['limits'])
    threshold = np.count_nonzero(distance < 16 * _EPS * (1 + np.abs(data['limits'])))
    joint = maximal_universal_joint.run(**{key: value for key, value in data.items()
                                           if key not in ('local_zero', 'limits', 'reference')})
    spectrum = np.linalg.eigvalsh(joint.response)
    near = np.flatnonzero(~expected.no_response & (spectrum[:, 0] < 64 * 4 * _EPS * spectrum[:, -1]))
    assert threshold <= .01 * distance.size and len(near) <= .02 * count
    return SimpleNamespace(**actual)


@pytest.mark.simulator
@pytest.mark.compiled
def test_one_side_and_inward_motion(launch):
    from neuron_sim.constraint.maximal.max_universal_limits import kernel as max_universal_limits
    data = _kernel_pair(8)
    for index in range(8):
        axis, side = divmod(index % 4, 2)
        data['limits'][index, axis] = [.25, 1.] if side == 0 else [-1., -.25]
        data['omega'][index, 1, axis] = (1 - 2 * side) * (1 if index >= 4 else -1)
    result = _kernel_check(launch, max_universal_limits.build(), data)
    np.testing.assert_array_equal(result.active.reshape(8, 4), np.tile(np.eye(4), (2, 1)))
    assert (result.impulse[:4].sum(axis=(1, 2)) > 0).all()
    np.testing.assert_array_equal(result.impulse[4:], 0.)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('iterations', [1, 2])
def test_kernel_coupled_release(launch, iterations):
    from neuron_sim.constraint.maximal.max_universal_limits import kernel as max_universal_limits
    data = _kernel_pair(1)
    data['local_axis'][0] = [[0, 0, 2], [3, 0, 0]]
    data['local_zero'][:] = [0, 1, 0]
    data['inv_mass'][0, 0] = data['inv_inertia'][0, 0] = 0
    data['inv_inertia'][0, 1, 0, 2] = data['inv_inertia'][0, 1, 2, 0] = .5
    data['omega'][0, 1] = [-1, 0, -.25]
    data['beta'][:] = 0
    result = _kernel_check(launch, max_universal_limits.build(iterations=iterations), data, iterations)
    target = np.array([.25, .875] if iterations == 1 else [0., 1.])
    assert (np.abs(result.impulse[0, :, 0] - target) <= 16 * _EPS * (1 + target)).all()
    if iterations == 2:
        assert result.impulse[0, 0, 0] == 0 and result.active[0, 0, 0] == 1


@pytest.mark.simulator
@pytest.mark.compiled
def test_fixed_turns(launch):
    from neuron_sim.constraint.maximal.max_universal_limits import kernel as max_universal_limits
    data = _kernel_pair(7)
    data['inv_inertia'][::2, 0] = data['inv_mass'][::2, 0] = 0
    data['inv_inertia'][1::2, 1] = data['inv_mass'][1::2, 1] = 0
    data['velocity'][:, 0] = [1, 2, 3]
    data['omega'][:, 0] = [.25, -.5, .75]
    data['xquat'][:, 1, 0] = -1
    data['reference'][:] = [6., -6.]
    data['limits'][:] = [[5., 6.], [-6., -5.]]
    data['reference'][-1] = [np.pi, -np.pi]
    result = _kernel_check(launch, max_universal_limits.build(), data)
    assert result.coordinate[-1, 0] > 6 and result.coordinate[-1, 1] == 0


@pytest.mark.simulator
@pytest.mark.compiled
def test_kernel_no_response(launch):
    from neuron_sim.constraint.maximal.max_universal_limits import kernel as max_universal_limits
    data = _kernel_pair(10)
    data['velocity'][:] = [.25, -.5, -0.]
    data['omega'][:] = .5
    data['limits'][:, 0] = [.2, .6]
    data['local_axis'][0, 1] = [-1, 0, 0]
    data['local_axis'][1, 0] = 0
    data['local_zero'][2, 1] = [0, 1, 0]
    data['valid'][3] = False
    data['dt'][3] = 0
    data['inv_mass'][4] = data['inv_inertia'][4] = 0
    data['inv_inertia'][5] = 0
    data['inv_inertia'][6, :, 0, 0] = 0
    data['local_zero'][7] = 0
    data['inv_inertia'][8, :, 2, 2] = _EPS
    data['limits'][9, 1] = [.25, 1.]
    data['inv_inertia'][9, :, :2, :2] = 1
    result = _kernel_check(launch, max_universal_limits.build(), data)
    assert result.no_response.all()


def _moving(count, seed):
    rng = np.random.default_rng(seed)
    data = _kernel_pair(count)
    for key in ('xpos', 'local_anchor', 'velocity', 'omega'):
        data[key][:] = rng.uniform(-.35, .35, data[key].shape)
    data['inv_mass'][:] = rng.uniform(.6, 1.4, (count, 2))
    data['beta'][:] = rng.uniform(.04, .15, count)
    data['dt'][:] = rng.uniform(.09, .17, count)
    for index in range(count):
        base = rng.normal(size=4)
        base /= np.linalg.norm(base)
        other = base.copy()
        for axis, angle in ((0, [.7, -.65, .2][index % 3]), (2, rng.uniform(-.25, .25)),
                            (1, [-.8, .15, .6, -.2][index % 4])):
            mujoco.mju_quatIntegrate(other, np.eye(3)[axis], angle)
        data['xquat'][index] = base, other
        for end, quat in enumerate((base, other)):
            frame = np.empty(9)
            mujoco.mju_quat2Mat(frame, quat)
            frame = frame.reshape(3, 3)
            data['inv_inertia'][index, end] = frame @ np.diag([.65, 1.1, 1.5]) @ frame.T
        if index % 5 in (1, 2):
            fixed = index % 5 - 1
            data['inv_mass'][index, fixed] = data['inv_inertia'][index, fixed] = 0
    return data


@pytest.mark.simulator
@pytest.mark.compiled
def test_same_build_new_frame(launch):
    from neuron_sim.constraint.maximal.max_universal_limits import kernel as max_universal_limits
    kernel = max_universal_limits.build(iterations=3)
    data = _moving(7, 130)
    before = _kernel_check(launch, kernel, data, 3)
    data['xquat'][:] = data['xquat'][:, ::-1].copy()
    data['local_zero'][:, 0] = [0., 2., .5]
    data['omega'] *= -1
    data['valid'][2] = False
    after = _kernel_check(launch, kernel, data, 3)
    assert not np.array_equal(before.coordinate, after.coordinate)
    assert not np.array_equal(before.active, after.active)
    assert not np.array_equal(before.joint_impulse, after.joint_impulse)


@pytest.mark.simulator
@pytest.mark.compiled
def test_eccentric_tail_129(launch):
    from neuron_sim.constraint.maximal.max_universal_limits import kernel as max_universal_limits
    data = _moving(129, 30011)
    data['xquat'][-1] = [1, 0, 0, 0]
    data['limits'][-1, 0] = 0
    result = _kernel_check(launch, max_universal_limits.build(), data)
    assert not result.no_response.any()
    assert result.active[-1, 0].all() and result.active[0].sum() == 2
    assert np.any(result.joint_impulse[-1] != 0.)
