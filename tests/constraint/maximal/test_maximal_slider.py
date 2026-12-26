"""Dense world-space constraints and closed-form slider motions, then the kernel against the reference.

The kernel cases check float32 slider fields, closed motions and exact inactive lanes, and run the lowered trn2
program, including every physical tail batch.
"""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.constraint.maximal.maximal_slider import reference as numpy_ref
from neuron_sim.constraint.maximal.maximal_slider.reference import run
from tests.support.chip_probe import resources
from tests.support.fixtures import assert_fields


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _rotation(quat):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, quat)
    return matrix.reshape(3, 3)


def _inputs(dtype, count=7):
    rng = np.random.default_rng(803)
    shape = (count, 2, 3)

    def unit(size):
        values = rng.normal(size=size)
        return values / np.linalg.norm(values, axis=-1, keepdims=True)

    quat = unit((count, 2, 4))
    rotations = np.array([[_rotation(body) for body in pair] for pair in quat])
    inertia = rotations @ np.diag([0.5, 0.9, 1.4]) @ rotations.swapaxes(-1, -2)
    fields = dict(xpos=rng.uniform(-0.5, 0.5, shape), xquat=quat, local_anchor=rng.uniform(-0.4, 0.4, shape),
                  local_axis=rng.normal(size=(count, 3)), refquat=unit((count, 4)), velocity=rng.normal(size=shape),
                  omega=rng.normal(size=shape), inv_mass=rng.uniform(0.6, 1.5, (count, 2)), inv_inertia=inertia,
                  beta=rng.uniform(0, 0.08, count), dt=rng.uniform(0.04, 0.1, count))
    return {name: value.astype(dtype) for name, value in fields.items()} | {'valid': np.ones(count, bool)}


def _skew(vector):
    first, second, third = vector
    return np.array([[0, -third, second], [third, 0, -first], [-second, first, 0]])


def _dense(xpos, xquat, local_anchor, local_axis, refquat, velocity, omega, inv_mass, inv_inertia, beta, dt, valid):
    rotations = np.stack([_rotation(quat) for quat in xquat])
    offsets = (rotations @ local_anchor[..., None])[..., 0]
    anchors = xpos + offsets
    gap = anchors[1] - anchors[0]
    axis = local_axis / np.linalg.norm(local_axis)
    seed = np.eye(3)[1 if abs(axis[1]) < 0.5 else 2]
    normal = np.cross(axis, np.cross(seed, axis))
    normal /= np.linalg.norm(normal)
    frame = np.stack([axis, normal, np.cross(axis, normal)]) @ rotations[0].T
    target = np.empty(4)
    difference = np.empty(3)
    mujoco.mju_mulQuat(target, xquat[0], refquat)
    mujoco.mju_subQuat(difference, xquat[1], target)
    coordinates = frame @ gap
    error = np.r_[coordinates[1:], _rotation(target) @ difference]

    identity = np.eye(3)
    point = np.hstack((-identity, _skew(offsets[0]), identity, -_skew(offsets[1])))
    derivative = frame @ point
    derivative[:, 3:6] += frame @ _skew(gap)
    jac = np.zeros((5, 12))
    jac[:2] = derivative[1:]
    jac[2:, 3:6] = -identity
    jac[2:, 9:] = identity
    inverse = np.zeros((12, 12))
    inverse[:3, :3] = inv_mass[0] * identity
    inverse[3:6, 3:6] = inv_inertia[0]
    inverse[6:9, 6:9] = inv_mass[1] * identity
    inverse[9:, 9:] = inv_inertia[1]
    twist = np.hstack((velocity, omega)).ravel()
    response = jac @ inverse @ jac.T
    bias = beta * error / dt if valid else np.zeros(5)
    committed = bool(valid) and np.linalg.matrix_rank(response) == 5
    impulse = np.linalg.solve(response, -jac @ twist - bias) if committed else np.zeros(5)
    after = twist + inverse @ jac.T @ impulse
    bodies = after.reshape(2, 6)
    return dict(anchors=anchors, frame=frame, displacement=coordinates[0], axial_velocity=derivative[0] @ twist,
                error=error, row_velocity=jac @ twist, response=response, impulse=impulse, velocity=bodies[:, :3],
                omega=bodies[:, 3:], axial_velocity_after=derivative[0] @ after, residual=jac @ after + bias,
                committed=committed)


def _close(actual, expected):
    assert_fields({'solve_m_residual': actual}, {'solve_m_residual': np.asarray(expected)},
                  'solve_m', dtype=actual.dtype)


def _check(inputs):
    before = {key: value.copy() for key, value in inputs.items()}
    rows = [_dense(**{key: value[index].astype(np.float64) for key, value in inputs.items()})
            for index in range(len(inputs['valid']))]
    result = run(**inputs)
    for key in inputs:
        np.testing.assert_array_equal(inputs[key], before[key])
    for key, actual in result._asdict().items():
        expected = np.array([row[key] for row in rows])
        assert actual.shape == expected.shape, key
        if key == 'committed':
            assert actual.dtype == np.bool_
            np.testing.assert_array_equal(actual, expected)
        else:
            assert actual.dtype == inputs['xpos'].dtype, key
            _close(actual, expected)
    return result


@pytest.mark.parametrize('count', [1, 7, 129])
def test_dense_eccentric(dtype, count):
    assert _check(_inputs(dtype, count)).committed.all()


@pytest.mark.parametrize('fixed', [0, 1])
def test_prescribed_motion(dtype, fixed):
    inputs = _inputs(dtype)
    inputs['inv_mass'][:, fixed] = 0
    inputs['inv_inertia'][:, fixed] = 0
    result = _check(inputs)
    for key in ('velocity', 'omega'):
        np.testing.assert_array_equal(getattr(result, key)[:, fixed], inputs[key][:, fixed])


def _aligned(dtype):
    inputs = _inputs(dtype, 1)
    for key in ('xpos', 'local_anchor', 'velocity', 'omega'):
        inputs[key].fill(0)
    inputs['xquat'][:] = inputs['refquat'][:] = [1, 0, 0, 0]
    inputs['local_axis'][:] = [2, 0, 0]
    return inputs


@pytest.mark.parametrize('speed', [-3, 0, 2])
def test_free_slide_rotated_axis(dtype, speed):
    inputs = _aligned(dtype)
    inputs['xquat'][:] = [0.5, 0.5, 0.5, 0.5]
    inputs['xpos'][0, 1, 1] = -4
    inputs['velocity'][0, 1, 1] = speed
    result = _check(inputs)
    np.testing.assert_array_equal(result.displacement, -4)
    np.testing.assert_array_equal(result.axial_velocity_after, speed)
    np.testing.assert_array_equal(result.impulse, 0)
    np.testing.assert_array_equal(result.velocity, inputs['velocity'])


def test_rotating_frame(dtype):
    inputs = _aligned(dtype)
    inputs['xpos'][0, 1] = [3, 1, 0]
    inputs['omega'][:] = [0, 0, 2]
    inputs['velocity'][0, 1] = [2, 6, 0]
    inputs['beta'].fill(0)
    result = _check(inputs)
    np.testing.assert_array_equal(result.row_velocity, 0)
    np.testing.assert_array_equal(result.axial_velocity, 4)
    np.testing.assert_array_equal(result.impulse, 0)


def test_axial_motion_under_load(dtype):
    inputs = _inputs(dtype)
    inputs['local_axis'][:] = [0, 1, 0]
    inputs['xquat'][:, 0] = [0.5, 0.5, 0.5, 0.5]
    baseline = _check(inputs)
    inputs['velocity'][:, 1, 2] += 2
    shifted = _check(inputs)
    _close(shifted.impulse, baseline.impulse)
    _close(shifted.axial_velocity_after, baseline.axial_velocity_after + 2)


def test_orientation_bias(dtype):
    inputs = _aligned(dtype)
    inputs['inv_mass'][0, 0] = 0
    inputs['inv_inertia'][0, 0] = 0
    inputs['refquat'][0] = [0.5, 0.5, 0.5, 0.5]
    inputs['beta'][:] = inputs['dt'][:] = 0.125
    result = _check(inputs)
    _close(result.omega[0, 1], np.full(3, 2 * np.pi / (3 * np.sqrt(3))))
    np.testing.assert_array_equal(result.velocity, 0)


@pytest.mark.parametrize('sign', [-1, 1])
def test_relative_target(dtype, sign):
    inputs = _aligned(dtype)
    inputs['xquat'][0, 0] = [0.5, 0.5, 0.5, 0.5]
    inputs['refquat'][0] = [0, 1, 0, 0]
    inputs['xquat'][0, 1] = sign * np.array([-0.5, 0.5, 0.5, -0.5])
    result = _check(inputs)
    np.testing.assert_array_equal(result.error, 0)
    np.testing.assert_array_equal(result.impulse, 0)


def test_mixed_singular_disabled(dtype):
    inputs = _inputs(dtype)
    inputs['inv_mass'][:2] = 0
    inputs['inv_inertia'][0] = 0
    inputs['inv_inertia'][1, 1] = 0
    inputs['inv_inertia'][2, :, 2] = 0
    inputs['inv_inertia'][2, :, :, 2] = 0
    inputs['valid'][3] = False
    inputs['dt'][3] = 0
    with np.errstate(all='raise'):
        result = _check(inputs)
    np.testing.assert_array_equal(result.committed, [False] * 4 + [True] * 3)
    np.testing.assert_array_equal(result.impulse[:4], 0)
    for key in ('velocity', 'omega'):
        np.testing.assert_array_equal(getattr(result, key)[:4], inputs[key][:4])


CASES = ('single', 'small', 'tail', 'fixed0', 'fixed1', 'mixed', 'nonfinite', 'spectral', 'rotating',
         'reference', 'slide-', 'slide+', 'axis-x', 'axis-y', 'axis-z', 'axis-oblique', 'stress')


def inputs_for(case):
    if case in ('rotating', 'reference', 'slide-', 'slide+'):
        data = _aligned(np.float32)
        if case == 'rotating':
            data['xpos'][0, 1] = [3, 1, 0]
            data['omega'][:] = [0, 0, 2]
            data['velocity'][0, 1] = [2, 6, 0]
            data['beta'][:] = 0
        elif case == 'reference':
            data['refquat'][:] = [.5, .5, .5, .5]
            data['inv_mass'][:, 0] = data['inv_inertia'][:, 0] = 0
            data['beta'][:] = data['dt'][:] = .125
        else:
            data['xquat'][:] = [.5, .5, .5, .5]
            data['xpos'][0, 1, 1] = -4
            data['velocity'][0, 1, 1] = -3 if case == 'slide-' else 2
        return data
    count = {'single': 1, 'tail': 129, 'mixed': 131, 'stress': 2048}.get(case, 7)
    data = _inputs(np.float32, count)
    mass, inertia = data['inv_mass'], data['inv_inertia']
    if case.startswith('fixed'):
        side = int(case[-1])
        mass[:, side] = inertia[:, side] = 0
    elif case.startswith('axis-'):
        data['local_axis'][:] = {'axis-x': [2, 0, 0], 'axis-y': [0, -3, 0], 'axis-z': [0, 0, 4],
                                 'axis-oblique': [-1, 2, 3]}[case]
    elif case == 'mixed':
        mass[::8] = inertia[::8] = 0
        mass[1::8] = inertia[1::8, 1] = 0
        inertia[2::8, :, 2] = inertia[2::8, :, :, 2] = 0
        data['valid'][3::8] = False
        data['dt'][3::8] = data['local_axis'][3::8] = 0
        mass[4::8, 0] = inertia[4::8, 0] = 0
        mass[5::8, 1] = inertia[5::8, 1] = 0
        data['velocity'][::8, 0, 0] = -0.
    elif case == 'spectral':
        data['xpos'][:] = data['local_anchor'][:] = 0
        data['xquat'][:] = data['refquat'][:] = [1, 0, 0, 0]
        data['local_axis'][:] = [1, 0, 0]
        mass[:] = .5
        inertia[:] = np.eye(3) * .5
        inertia[:, :, 2, 2] = np.arange(2, 9)[:, None] * np.finfo(np.float32).eps / 2
    elif case == 'nonfinite':
        data['valid'][1:4] = False
        data['velocity'][1:4, 1, 0] = [np.nan, np.inf, -np.inf]
    return data


def check(case, data, result):
    with np.errstate(invalid='ignore'):
        expected = numpy_ref.run(**data)
    np.testing.assert_array_equal(result.committed, expected.committed, strict=True)
    inactive = ~expected.committed
    fixed = (data['inv_mass'] == 0) & ~(data['inv_inertia'] != 0).any(axis=(-1, -2))
    for name in ('velocity', 'omega'):
        exact = fixed | inactive[:, None]
        np.testing.assert_array_equal(getattr(result, name)[exact].view(np.uint32), data[name][exact].view(np.uint32))
    np.testing.assert_array_equal(result.impulse[inactive].view(np.uint32), 0)
    gain = np.divide(data['beta'], data['dt'], where=data['valid'], out=np.zeros_like(data['beta']))
    bias = gain[:, None] * expected.error
    worst = (-1., '', ())
    for name in expected._fields[:-1]:
        actual, target = getattr(result, name), getattr(expected, name)
        assert actual.dtype == target.dtype == np.float32 and actual.shape == target.shape
        finite = np.isfinite(target)
        np.testing.assert_array_equal(np.isfinite(actual), finite)
        np.testing.assert_array_equal(actual[~finite], target[~finite])
        scale = np.abs(target.astype(np.float64))
        if name == 'residual':
            scale = np.abs(target.astype(np.float64) - bias) + np.abs(bias)
        elif name in ('velocity', 'omega'):
            scale[finite] = np.abs(data[name][finite]) + np.abs(target[finite].astype(np.float64) - data[name][finite])
        ratio = np.zeros(target.shape, np.float64)
        ratio[finite] = np.abs(actual[finite].astype(np.float64) - target[finite]) / (
            16 * np.finfo(np.float32).eps * (scale[finite] + 1))
        position = tuple(map(int, np.unravel_index(ratio.argmax(), target.shape)))
        worst = max(worst, (float(ratio.max()), name, position))
    summary = f'{case} max_ratio={worst[0]:.10g} field={worst[1]} env={worst[2][0]} component={worst[2][1:]}'
    assert worst[0] <= 1, summary
    if case.startswith('slide') or case == 'rotating':
        speed = {'slide-': -3, 'slide+': 2, 'rotating': 4}[case]
        np.testing.assert_array_equal(result.displacement, 3 if case == 'rotating' else -4)
        np.testing.assert_array_equal(result.axial_velocity, speed)
        np.testing.assert_array_equal(result.axial_velocity_after, speed)
        np.testing.assert_array_equal(result.impulse, 0)
        np.testing.assert_array_equal(result.residual, 0)
    elif case == 'spectral':
        np.testing.assert_array_equal(result.committed, [False] * 4 + [True] * 3)
    elif case == 'mixed':
        np.testing.assert_array_equal(result.committed, np.arange(len(inactive)) % 8 >= 4)


def launch(kernel, data, execute):
    count = len(data['valid'])
    batches = []
    with patch.object(numpy_ref, 'run', side_effect=AssertionError('unexpected reference call')):
        for args in kernel.batches(SimpleNamespace(nenv=count, **data)):
            outputs = execute(*args)
            assert len(outputs) == 13
            for index, output in enumerate(outputs):
                assert output.shape[:2] == (128, kernel.G)
                assert output.dtype == (np.int32 if index == 12 else np.float32)
            assert np.isin(outputs[-1], [0, 1]).all()
            batches.append(outputs)
    tails = ((2, 3), (3, 3), (), (), (5,), (5,), (5, 5), (5,), (2, 3), (2, 3), (), (5,), ())
    fields = [np.concatenate(parts).reshape(-1, *tail)[:count]
              for parts, tail in zip(zip(*batches, strict=True), tails, strict=True)]
    fields[-1] = fields[-1].astype(bool)
    return numpy_ref.SliderResult(*fields)


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_slider(case):
    from neuron_sim.constraint.maximal.maximal_slider import kernel as maximal_slider
    from neuron_sim.runtime import conv as _conv

    data = inputs_for(case)
    kernel = maximal_slider.build(G=16 if case == 'stress' else 1)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    assert kernel.instructions['DMA'] == 25
    check(case, data, launch(kernel, data, kernel.simulate_batch))


@pytest.mark.simulator
def test_padding_and_neighbors():
    from neuron_sim.constraint.maximal.maximal_slider import kernel as maximal_slider

    kernel = maximal_slider.build(G=2)
    data = inputs_for('mixed')
    args = next(kernel.batches(SimpleNamespace(nenv=131, **data)))
    baseline = kernel.simulate_batch(*args)
    check('mixed', data, launch(kernel, data, kernel.simulate_batch))
    for field in args:
        flat = field.reshape(256, -1)
        flat[131:] = flat[6]
        flat[3] = flat[5]
    changed = kernel.simulate_batch(*args)
    keep = np.arange(131) != 3
    for before, after in zip(baseline, changed, strict=True):
        np.testing.assert_array_equal(before.reshape(256, -1)[:131][keep], after.reshape(256, -1)[:131][keep])


@pytest.mark.simulator
def test_repeated_axis_changes():
    from neuron_sim.constraint.maximal.maximal_slider import kernel as maximal_slider

    data = inputs_for('small')
    for axis in ('axis-x', 'axis-y', 'axis-oblique', 'axis-z', 'axis-x'):
        data['local_axis'][:] = inputs_for(axis)['local_axis']
        result = maximal_slider.run(**data)
        check(axis, data, result)
        data.update(velocity=result.velocity, omega=result.omega)


@pytest.mark.simulator
def test_wrong_lever_sign():
    from neuron_sim.constraint.maximal.maximal_slider import kernel as maximal_slider
    from neuron_sim.runtime import conv as _conv

    data = inputs_for('rotating')
    original = _conv.Context.issue

    def wrong_sign(context, op, dst, left, right=None):
        if op == 'add' and left == dst and dst.shape == (1, 3) and context.shapes[dst.slot][-2:] == (2, 3):
            op = 'sub'
        original(context, op, dst, left, right)

    with patch.object(_conv.Context, 'issue', wrong_sign):
        wrong = maximal_slider.run(**data)
    with pytest.raises(AssertionError, match='max_ratio'):
        check('rotating', data, wrong)


@pytest.fixture
def kernel(request):
    from neuron_sim.constraint.maximal.maximal_slider import kernel as maximal_slider
    from neuron_sim.runtime import conv as _conv

    built = maximal_slider.build(G=getattr(request, 'param', 1))
    assert 0 < built.sbuf_peak <= _conv.CAPACITY
    return built


@pytest.mark.compiled
def test_neff(kernel):
    report = kernel.compile()
    assert Path(report['neff']).stat().st_size > 0
    assert report['compiled_opcodes']['TENSOR_TENSOR'] > 0


@pytest.fixture
def execute(kernel, tmp_path, monkeypatch):
    from neuron_sim.runtime import conv as _conv

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    from tests.support import compiled as compiled_support

    compiler = compiled_support._compile_bir_to_neff

    def with_allocations(graph, options, inputs):
        flags = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
        return compiler(graph, replace(options, neuronx_cc_args=flags), inputs)

    monkeypatch.setattr(compiled_support, '_compile_bir_to_neff', with_allocations)

    def compiled(*args):
        folder = tmp_path / str(len(list(tmp_path.iterdir())))
        folder.mkdir()
        path, outputs = compiled_support.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                      simulate_compiled=True)
        assert Path(path) == folder / 'kernel.neff'
        stats = resources(folder)
        assert stats['neff_bytes'] > 0 and stats['instructions']['Vector'] > 0
        assert 0 < stats['sbuf_bytes_per_partition'] <= kernel.sbuf_peak <= _conv.CAPACITY
        assert stats['instructions']['DMA'] == kernel.instructions['DMA']
        return outputs

    return compiled


@pytest.mark.compiled
@pytest.mark.parametrize(('case', 'kernel'), [(case, 16 if case == 'stress' else 1) for case in CASES],
                         indirect=['kernel'])
def test_compiled(case, kernel, execute):
    data = inputs_for(case)
    check(case, data, launch(kernel, data, execute))


@pytest.mark.compiled
def test_switch_and_isolate(kernel, execute):
    data = inputs_for('small')
    for axis in ('axis-x', 'axis-oblique', 'axis-y', 'axis-z'):
        data['local_axis'][:] = inputs_for(axis)['local_axis']
        result = launch(kernel, data, execute)
        check(axis, data, result)
        if axis != 'axis-z':
            data.update(velocity=result.velocity, omega=result.omega)
    data['valid'][0] = False
    data['dt'][0] = 0
    changed = launch(kernel, data, execute)
    check('disabled', data, changed)
    for name in result._fields:
        np.testing.assert_array_equal(getattr(changed, name)[1:], getattr(result, name)[1:])
