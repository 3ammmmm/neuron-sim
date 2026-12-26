"""Independent dense differentiation and closed-form cylindrical motions.

Identical physical batches through NKI and the trn2 compiler simulator.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.constraint.maximal.maximal_cylindrical import reference as numpy_ref
from neuron_sim.constraint.maximal.maximal_cylindrical.reference import run
from tests.support import compiled
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _inputs(dtype, count=7):
    rng = np.random.default_rng(24024)
    shape = (count, 2, 3)
    quat = rng.uniform(-0.18, 0.18, (count, 2, 4))
    quat[..., 0] = 1
    quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
    factor = rng.normal(0, 0.23, (*shape, 3))
    arrays = dict(xpos=rng.uniform(-0.4, 0.4, shape), xquat=quat,
                  local_anchor=rng.uniform(-0.3, 0.3, shape),
                  local_axis=rng.uniform(-0.12, 0.12, shape) + [0, 0, 1.5],
                  velocity=rng.uniform(-1, 1, shape), omega=rng.uniform(-1, 1, shape),
                  inv_inertia=factor @ factor.swapaxes(-1, -2) + np.eye(3),
                  inv_mass=rng.uniform(0.6, 1.4, shape[:2]),
                  beta=rng.uniform(0, 0.12, count), dt=rng.uniform(0.05, 0.1, count))
    return {key: value.astype(dtype) for key, value in arrays.items()} | {'valid': np.ones(count, bool)}


def _dense(xpos, xquat, local_anchor, local_axis, velocity, omega, inv_inertia, inv_mass, beta, dt):
    rotation = np.empty((2, 3, 3))
    inverse = np.zeros((12, 12))
    for body, start in enumerate((0, 6)):
        mujoco.mju_quat2Mat(rotation[body].ravel(), xquat[body])
        inverse[start:start + 3, start:start + 3] = inv_mass[body] * np.eye(3)
        inverse[start + 3:start + 6, start + 3:start + 6] = inv_inertia[body]
    arms = np.einsum('bij,bj->bi', rotation, local_anchor)
    anchors = xpos + arms
    gap = anchors[1] - anchors[0]
    unit = local_axis / np.linalg.norm(local_axis, axis=1, keepdims=True)
    axes = np.einsum('bij,bj->bi', rotation, unit)
    seed = np.eye(3)[1 if abs(unit[0, 1]) < 0.5 else 2]
    second = np.cross(unit[0], seed)
    second /= np.linalg.norm(second)
    tangents = np.stack((np.cross(second, unit[0]), second)) @ rotation[0].T
    error = np.r_[tangents @ gap, tangents @ axes[1]]
    jac = np.empty((4, 12))
    for column, mode in enumerate(np.eye(12)):
        translation, spin = np.split(mode.reshape(2, 6), 2, axis=1)
        points = translation + np.cross(spin, arms)
        rates = np.cross(spin[0], tangents)
        jac[:2, column] = rates @ gap + tangents @ (points[1] - points[0])
        jac[2:, column] = rates @ axes[1] + tangents @ np.cross(spin[1], axes[1])
    twist = np.hstack((velocity, omega)).ravel()
    relative = jac @ twist
    response = jac @ inverse @ jac.T
    bias = beta * error / dt
    impulse = np.linalg.solve(response, -relative - bias)
    updated = (twist + inverse @ jac.T @ impulse).reshape(2, 6)
    position, orientation = xpos.copy(), xquat.copy()
    for body in range(2):
        if inv_mass[body] or inv_inertia[body].any():
            position[body] += dt * updated[body, :3]
            local_spin = rotation[body].T @ updated[body, 3:]
            mujoco.mju_quatIntegrate(orientation[body], local_spin, dt)
    return (anchors, axes, error, jac, relative, bias, response, impulse,
            updated[:, :3], updated[:, 3:], position, orientation)


def _close(actual, expected):
    expected = np.asarray(expected, np.float64)
    assert actual.shape == expected.shape
    bound = 16 * np.finfo(actual.dtype).eps * (1 + np.abs(expected))
    ratio = np.max(np.abs(actual.astype(np.float64) - expected) / bound)
    assert ratio <= 1, ratio


def _unchanged(result, data, index):
    for name in ('velocity', 'omega', 'xpos', 'xquat'):
        assert getattr(result, name)[index].tobytes() == data[name][index].tobytes()


def _reference_check(data):
    before = {name: value.copy() for name, value in data.items()}
    references = [_dense(**{key: value[index].astype(np.float64) for key, value in data.items() if key != 'valid'})
                  for index in range(len(data['xpos']))]
    result = run(**data)
    for name, value in data.items():
        assert value.tobytes() == before[name].tobytes()
    np.testing.assert_array_equal(result.no_response, np.zeros_like(data['valid']), strict=True)
    for actual, expected in zip(result[:-1], zip(*references, strict=True), strict=True):
        assert actual.dtype == data['xpos'].dtype
        _close(actual, expected)
    return result


@pytest.mark.parametrize('count', [1, 7, 129])
def test_dense_eccentric(dtype, count):
    result = _reference_check(_inputs(dtype, count))
    assert np.all(np.any(result.response[:, :2, 2:] != 0, axis=(1, 2)))


@pytest.mark.parametrize('fixed', [0, 1])
def test_prescribed_end(dtype, fixed):
    data = _inputs(dtype)
    data['inv_mass'][:, fixed] = 0
    data['inv_inertia'][:, fixed] = 0
    result = _reference_check(data)
    _unchanged(result, data, (slice(None), fixed))


def _aligned(dtype, count=1):
    data = _inputs(dtype, count)
    for name in ('xpos', 'local_anchor', 'velocity', 'omega'):
        data[name].fill(0)
    data['local_axis'][:] = [0, 0, 2]
    data['xquat'][:] = [1, 0, 0, 0]
    data['xpos'][:, 1, 2] = 2
    data['dt'].fill(0.125)
    return data


@pytest.mark.parametrize(('slide', 'spin'), [(0, 0), (-3, 0), (0, 2), (3, -2)])
def test_reference_free_motion(dtype, slide, spin):
    data = _aligned(dtype)
    data['xquat'][:] = [0.5, 0.5, 0.5, 0.5]
    data['xpos'][0, 1] = [2, 0, 0]
    data['velocity'][0, 1, 0] = slide
    data['omega'][0, 1, 0] = spin
    data.update(valid=True, dt=0.125, beta=0.2)
    result = run(**data)
    assert not result.no_response[0]
    np.testing.assert_array_equal(result.impulse, 0)
    _close(result.velocity, data['velocity'])
    _close(result.omega, data['omega'])
    _close(result.xpos[0], [[0, 0, 0], [2 + slide / 8, 0, 0]])
    cosine, sine = np.cos(spin / 16) / 2, np.sin(spin / 16) / 2
    _close(result.xquat[0, 1], [cosine - sine, cosine + sine, cosine - sine, cosine + sine])


def test_common_rotation(dtype):
    data = _aligned(dtype)
    data['omega'][:] = [0, 1, 0]
    data['velocity'][0, 1] = [2, 0, 0]
    result = _reference_check(data)
    np.testing.assert_array_equal(result.impulse, 0)
    _close(result.xquat[0], [[np.cos(1 / 16), 0, np.sin(1 / 16), 0]] * 2)


def test_world_rotation_covariance(dtype):
    data = _inputs(dtype)
    data['local_axis'] = np.roll(data['local_axis'], -1, axis=-1)
    original = _reference_check(data)
    for name in ('xpos', 'velocity', 'omega'):
        data[name] = np.roll(data[name], 1, axis=-1)
    data['inv_inertia'] = np.roll(data['inv_inertia'], (1, 1), axis=(-2, -1))
    for quat in data['xquat'].reshape(-1, 4):
        rotated = np.empty(4)
        mujoco.mju_mulQuat(rotated, np.full(4, 0.5), quat.astype(np.float64))
        quat[:] = rotated
    transformed = _reference_check(data)
    _close(transformed.impulse, original.impulse)
    _close(transformed.response, original.response)
    for name in ('xpos', 'velocity', 'omega'):
        _close(getattr(transformed, name), np.roll(getattr(original, name), 1, axis=-1))


def test_eccentric_free_spin(dtype):
    data = _aligned(dtype)
    data['local_anchor'][0, 1] = [1, 0, 0]
    data['xpos'][0, 1, 0] = -1
    data['omega'][0, 1] = [0, 0, 2]
    data['velocity'][0, 1] = [0, -2, 1]
    result = _reference_check(data)
    np.testing.assert_array_equal(result.impulse, 0)


def test_mixed_no_response(dtype):
    data = _aligned(dtype, 10)
    data['velocity'][:, 1] = [1, -2, 3]
    data['omega'][:, 0] = [1, 0, -1]
    data['valid'][0] = False
    data['dt'][0] = 0
    data['inv_mass'][1] = 0
    data['inv_inertia'][1:3] = 0
    data['local_axis'][3, 0] = 0
    data['local_axis'][4, 1] = [0, 0, 1e-18]
    data['local_axis'][5, 1] *= -1
    data['local_axis'][6, 0] = [1, 0, 0]
    data['local_axis'][7, 1, 0] = np.nan
    data['local_axis'][8, 0, 2] = np.inf
    with np.errstate(all='raise'):
        result = run(**data)
    np.testing.assert_array_equal(result.no_response, [True] * 9 + [False])
    _unchanged(result, data, slice(9))
    for field in (result.impulse, result.bias):
        np.testing.assert_array_equal(field[:9], 0)
    assert all(np.isfinite(field).all() for field in result)
    fresh = _reference_check({key: value[-1:] for key, value in data.items()})
    for batch, single in zip(result[:-1], fresh[:-1], strict=True):
        _close(batch[-1:], single)


@pytest.mark.parametrize('bad', ['dt', 'valid', 'precision'])
def test_bad_input(dtype, bad):
    data = _inputs(dtype)
    if bad == 'precision':
        data['omega'] = data['omega'].astype(np.float64 if dtype == np.float32 else np.float32)
    else:
        data[bad] = 0
    with pytest.raises(ValueError):
        run(**data)


def _mixed():
    data = _inputs(np.float32, 129)
    for name, values in _aligned(np.float32, 18).items():
        data[name][:18] = values
    data['xquat'][:4] = [.5, .5, .5, .5]
    data['xpos'][:4, 1] = [2, 0, 0]
    data['velocity'][:4, 1, 0] = [0, -3, 0, 3]
    data['omega'][:4, 1, 0] = [0, 0, 2, -2]
    data['omega'][4] = [0, 1, 0]
    data['velocity'][4, 1] = [2, 0, 0]
    data['local_anchor'][5, 1] = [1, 0, 0]
    data['xpos'][5, 1, 0] = -1
    data['omega'][5, 1] = [0, 0, 2]
    data['velocity'][5, 1] = [0, -2, 1]
    data['velocity'][6:18, 1] = [1, -2, 3]
    data['omega'][6:18, 0] = [1, 0, -1]
    data['valid'][6] = False
    data['dt'][6] = np.nan
    data['inv_mass'][7] = 0
    data['inv_inertia'][7:9] = 0
    data['local_axis'][9, 0] = 0
    data['local_axis'][10, 1] = [0, 0, 1e-18]
    data['local_axis'][11, 1] *= -1
    data['local_axis'][12, 0] = [1, 0, 0]
    data['local_axis'][13, 1, 0] = np.nan
    data['local_axis'][14, 0, 2] = np.inf
    data['xpos'][15:18] = 0
    data['inv_mass'][15:18] = 1
    data['inv_inertia'][15:18] = np.eye(3)
    data['inv_inertia'][15:18, :, 0, 0] = np.array([2.**-22, 2.**-21, 2.**-13])[:, None]
    for body in range(2):
        data['inv_inertia'][18 + body, body] = 0
        data['inv_mass'][18 + body, body] = 0
    data['local_axis'][20:64] = np.roll(data['local_axis'][20:64], -1, axis=-1)
    data['inv_mass'][64] = 0
    data['inv_inertia'][64, 1] = 0
    return data


def _compiled(data, folder):
    from nki import _config

    from neuron_sim.constraint.maximal.maximal_cylindrical import kernel as joint
    from neuron_sim.runtime import conv as _conv

    compiler = compiled.namespace()
    kernel = joint.build()
    bound = joint.bind(**data)
    chunks = {name: [] for name in kernel.writes}
    for batch, args in enumerate(kernel.batches(bound)):
        directory = folder / str(batch)
        directory.mkdir()
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = compiler['compile_trn2'](kernel.function, *args, artifacts_dir=str(directory),
                                                     simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        log = (directory / 'log-neuron-cc.txt').read_text()
        assert '--target trn2' in log and 'bir_sim finished' in log
        report = resources(directory)
        assert 0 < report['sbuf_bytes_per_partition'] <= kernel.sbuf_peak <= _conv.CAPACITY
        assert report['instructions']['DMA'] == kernel.instructions['DMA']
        for name, values in zip(kernel.writes, outputs, strict=True):
            host = getattr(bound, name)
            assert values.dtype == (np.int32 if name == 'no_response' else np.float32)
            if name == 'no_response':
                assert np.isin(values, [0, 1]).all()
            rows = values.reshape(128, *host.shape[1:]).astype(host.dtype, copy=False)
            chunks[name].append(rows)
    return joint.CylindricalResult(*(np.concatenate(parts)[:bound.nenv] for parts in chunks.values()))


@pytest.fixture(scope='module', params=['nki', 'compiler'])
def execute(request, tmp_path_factory):
    def launch(data):
        from neuron_sim.constraint.maximal.maximal_cylindrical import kernel as joint
        from tests.support import kernel_contract_checks as _testing

        before = {name: values.tobytes() for name, values in data.items()}
        if request.param == 'nki':
            with _testing.simulator_only():
                result = joint.run(**data)
        else:
            result = _compiled(data, tmp_path_factory.mktemp('cylindrical'))
        for name, values in data.items():
            assert values.tobytes() == before[name]
        return result

    return launch


@pytest.fixture(scope='module')
def mixed(execute):
    data = _mixed()
    return data, execute(data), numpy_ref.run(**data)


def _kernel_check(actual, expected, indices):
    np.testing.assert_array_equal(actual.no_response[indices], expected.no_response[indices], strict=True)
    for name in expected._fields[:-1]:
        got = getattr(actual, name)[indices]
        ref = getattr(expected, name)[indices].astype(np.float64)
        assert got.dtype == np.float32 and got.shape == ref.shape and np.isfinite(got).all()
        ratio = np.abs(got - ref) / (16 * np.finfo(np.float32).eps * (1 + np.abs(ref)))
        assert ratio.max() <= 1, (name, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('count', [1, 7])
def test_eccentric(execute, count):
    from neuron_sim.constraint.maximal.maximal_cylindrical import kernel as joint

    data = _inputs(np.float32, count)
    result = execute(data)
    _kernel_check(result, numpy_ref.run(**data), slice(None))
    assert not result.no_response.any()
    assert np.any(result.response[:, :2, 2:] != 0)
    dense = [_dense(**{name: values[index].astype(np.float64) for name, values in data.items() if name != 'valid'})
             for index in range(count)]
    reference = joint.CylindricalResult(*(np.stack(part) for part in zip(*dense, strict=True)), np.zeros(count, bool))
    _kernel_check(result, reference, slice(None))


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('index', range(6), ids=['rest', 'slide', 'spin', 'both', 'common', 'eccentric-spin'])
def test_kernel_free_motion(mixed, index):
    data, result, reference = mixed
    _kernel_check(result, reference, index)
    assert not result.no_response[index]
    np.testing.assert_array_equal(result.impulse[index], 0)
    for name in ('velocity', 'omega'):
        np.testing.assert_array_equal(getattr(result, name)[index], data[name][index])
    if index < 4:
        assert result.xpos[index, 1, 0] == 2 + data['velocity'][index, 1, 0] / 8


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('index', [*range(6, 17), 64], ids=[
    'disabled', 'fixed-pair', 'rank-two', 'zero-axis', 'tiny', 'opposite', 'orthogonal', 'nan', 'inf',
    'below', 'cutoff', 'coupled-rank-three'])
def test_no_response(mixed, index):
    data, result, reference = mixed
    _kernel_check(result, reference, index)
    assert result.no_response[index]
    for name in ('velocity', 'omega', 'xpos', 'xquat'):
        assert getattr(result, name)[index].tobytes() == data[name][index].tobytes()
    for field in (result.bias, result.impulse):
        assert field[index].tobytes() == np.zeros(4, np.float32).tobytes()


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('body', [0, 1])
def test_prescribed(mixed, body):
    data, result, reference = mixed
    index = 18 + body
    _kernel_check(result, reference, index)
    assert not result.no_response[index] and result.impulse[index].any()
    for name in ('velocity', 'omega', 'xpos', 'xquat'):
        assert getattr(result, name)[index, body].tobytes() == data[name][index, body].tobytes()


@pytest.mark.simulator
@pytest.mark.compiled
def test_two_batches(mixed):
    data, result, reference = mixed
    assert len(result.xpos) == 129 and np.flatnonzero(result.no_response).tolist() == [*range(6, 17), 64]
    assert not np.array_equal(result.impulse[128], result.impulse[0])
    _kernel_check(result, reference, slice(None))
    assert np.any(result.xpos[128] != data['xpos'][128])


@pytest.mark.compiled
def test_compiler_neff():
    from neuron_sim.constraint.maximal.maximal_cylindrical import kernel as joint

    report = joint.build().compile()
    assert Path(report['neff']).stat().st_size > 0


@pytest.mark.simulator
def test_nki_broadcast():
    from neuron_sim.constraint.maximal.maximal_cylindrical import kernel as joint
    from tests.support import kernel_contract_checks as _testing

    data = _inputs(np.float32)
    data.update(valid=True, beta=.15, dt=.125)
    with _testing.simulator_only():
        result = joint.run(**data)
    _kernel_check(result, numpy_ref.run(**data), slice(None))
