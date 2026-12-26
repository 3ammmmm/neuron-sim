"""Dense virtual work and closed-form rack and pinion checks.

Run identical rack scenarios in both NKI execution environments.
"""

from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.constraint.maximal.maximal_rack_joint.reference import run
from neuron_sim.constraint.maximal.maximal_rack_joint.reference import run as reference


def _scene(dtype, count=1):
    def batch(value):
        return np.broadcast_to(value, (count,) + np.shape(value)).astype(dtype)

    vectors = np.zeros((4, 3))
    return dict(xpos=batch(vectors), xquat=batch([[1, 0, 0, 0]] * 4), local_anchor=batch(np.zeros((2, 2, 3))),
                velocity=batch(vectors), omega=batch(vectors), inv_mass=batch([0, 1, 0, 1]),
                inv_inertia=batch([np.eye(3) * scale for scale in (0, 1, 0, 1)]), body_id=np.arange(4).reshape(2, 2),
                local_axis=batch([[0, 0, 1], [1, 0, 0]]), pitch=batch(2), sign=batch(1), reference=batch(0),
                backlash=batch([0, 0]), beta=batch(0.125), dt=batch(0.125), valid=np.ones(count, bool),
                angle=batch(0), impulse=batch([0, 0]))


def _check(actual, expected, terms=None, steps=1):
    expected = np.asarray(expected, dtype=np.float64)
    scale = abs(expected) if terms is None else np.asarray(terms, dtype=np.float64)
    bound = 16 * np.finfo(actual.dtype).eps * steps * (scale + 1)
    ratio = np.max(abs(actual.astype(np.float64) - expected) / bound)
    assert ratio <= 1


def _mul(left, right):
    product = np.empty(4)
    mujoco.mju_mulQuat(product, left, right)
    return product


def _dense(xpos, xquat, local_anchor, velocity, omega, inv_mass, inv_inertia, body_id, local_axis,
           pitch, sign, reference, backlash, beta, dt, valid, angle, impulse):
    size = 6 * len(xpos)
    inverse = np.zeros((size, size))
    matrices = np.empty((len(xpos), 3, 3))
    for body, quat in enumerate(xquat):
        offset = 6 * body
        inverse[offset:offset + 3, offset:offset + 3] = np.eye(3) * inv_mass[body]
        inverse[offset + 3:offset + 6, offset + 3:offset + 6] = inv_inertia[body]
        mujoco.mju_quat2Mat(matrices[body].ravel(), quat)

    (base, tip), (guide, rack) = body_id
    conjugate = xquat[base] * [1, -1, -1, -1]
    relative = _mul(conjugate, xquat[tip])
    scalar, axial = relative[0], relative[1:] @ local_axis[0]
    principal = np.arctan2(2 * scalar * axial, scalar**2 - axial**2)
    twist = angle + np.arctan2(np.sin(principal - angle), np.cos(principal - angle))
    axis = matrices[guide] @ local_axis[1]
    start = matrices[guide] @ local_anchor[1, 0]
    end = matrices[rack] @ local_anchor[1, 1]
    gap = xpos[rack] + end - xpos[guide] - start
    coordinate = np.array([twist, gap @ axis])
    rows = np.empty((2, size))
    for column, basis in enumerate(np.eye(size)):
        linear, spin = np.split(basis.reshape(-1, 6), 2, axis=1)
        generator = np.r_[0., spin[tip] - spin[base]] / 2
        deriv = _mul(conjugate, _mul(generator, xquat[tip]))
        rows[0, column] = 2 * (scalar * (deriv[1:] @ local_axis[0]) - axial * deriv[0]) / (scalar**2 + axial**2)
        first = linear[guide] + np.cross(spin[guide], start)
        second = linear[rack] + np.cross(spin[rack], end)
        rows[1, column] = (second - first) @ axis + gap @ np.cross(spin[guide], axis)

    state = np.column_stack((velocity, omega)).ravel()
    weights = np.array([-sign * pitch, 1.])
    row = weights @ rows
    error = weights @ coordinate - reference
    response = row @ inverse @ row
    mass = 1 / response if valid and response > 0 else 0.
    active = np.array([error <= -backlash[0], error >= backlash[1]]) & bool(valid)
    bias = np.maximum(0, [-error, error] - backlash) * beta / dt if valid else np.zeros(2)
    result = state.copy()
    accumulated = np.zeros(2)
    for side in np.flatnonzero(active):
        if mass:
            normal = row if side == 0 else -row
            free = impulse[side] + (bias[side] - normal @ result) / response
            accumulated[side] = max(0, free)
            result += inverse @ normal * (accumulated[side] - impulse[side])
    updated = result.reshape(-1, 6)
    position, orientation = xpos.copy(), xquat.copy()
    for body in range(len(xpos)):
        if valid and inv_mass[body]:
            position[body] += dt * updated[body, :3]
            mujoco.mju_quatIntegrate(orientation[body], matrices[body].T @ updated[body, 3:], dt)
    return dict(coordinate=coordinate, speed=rows @ state, position_error=error, velocity_error=row @ state,
                active=active, bias=bias, effective_mass=mass, impulse=accumulated, velocity=updated[:, :3],
                omega=updated[:, 3:], residual=row @ result - bias[0] + bias[1], no_response=not mass,
                xpos=position, xquat=orientation, residual_scale=abs(row) @ abs(result) + sum(abs(bias)))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('pair', [(2, 3), (1, 2), (0, 1), (1, 0)])
def test_dense(dtype, count, pair):
    data = _scene(dtype, count)
    data['body_id'][1] = pair
    rng = np.random.default_rng(220)
    for key in ('xpos', 'local_anchor', 'velocity', 'omega', 'reference'):
        data[key][:] = rng.uniform(-0.75, 0.75, data[key].shape)
    for key in ('xquat', 'local_axis'):
        values = rng.normal(size=data[key].shape)
        if key == 'xquat':
            values[..., 0] = 3
        data[key][:] = values / np.linalg.norm(values, axis=-1, keepdims=True)
    data['pitch'][:] = rng.uniform(0.3, 1.5, count)
    data['sign'][::2] = -1
    data['backlash'][:] = [0.15, 0.23]
    data['impulse'][:] = rng.uniform(0, 0.5, (count, 2))
    data['inv_mass'][:] = rng.uniform(0.5, 1.5, (count, 4))
    factor = rng.normal(size=data['inv_inertia'].shape) / 3
    data['inv_inertia'][:] = factor @ factor.swapaxes(-1, -2) + np.eye(3)
    data['valid'][5::9] = False
    data['inv_mass'][3::6, 1] = 0
    data['inv_inertia'][3::6, 1] = 0
    before = {key: value.copy() for key, value in data.items()}
    result = run(**data)
    for key, value in before.items():
        np.testing.assert_array_equal(data[key], value)
    expected = [_dense(**{key: value if key == 'body_id' else value[index].astype(np.float64)
                          for key, value in before.items()}) for index in range(count)]
    if dtype == np.float32:
        errors = np.array([sample['position_error'] for sample in expected])
        limits = data['backlash'].astype(np.float64)
        distances = abs(np.column_stack((-errors, errors)) - limits)
        near = np.count_nonzero(distances < 16 * np.finfo(dtype).eps * (limits + 1))
        assert near <= 0.01 * distances.size
    for key, actual in result._asdict().items():
        target = np.array([sample[key] for sample in expected])
        assert actual.shape == target.shape
        if key in ('active', 'no_response'):
            np.testing.assert_array_equal(actual, target, strict=True)
        else:
            assert actual.dtype == dtype
            terms = [sample['residual_scale'] for sample in expected] if key == 'residual' else None
            _check(actual, target, terms)
    frozen = (data['inv_mass'] == 0) | ~data['valid'][:, None]
    for key in ('velocity', 'omega', 'xpos', 'xquat'):
        assert getattr(result, key)[frozen].tobytes() == data[key][frozen].tobytes()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('sign', [-1, 1])
def test_pinion_direction(dtype, sign):
    data = _scene(dtype)
    data['sign'][:] = sign
    data['omega'][0, 1, 2] = 3
    data['velocity'][0, 1, 2] = -7
    result = run(**data)
    _check(result.speed, [[3, 0]])
    _check(result.velocity_error, [-6 * sign])
    _check(result.effective_mass, [1 / 5])
    _check(result.velocity[:, 3, 0], [sign * 6 / 5])
    _check(result.omega[:, 1, 2], [3 / 5])
    _check(result.residual, [0])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('sign', [-1, 1])
def test_shared_body_once(dtype, sign):
    data = _scene(dtype)
    data['body_id'][1] = [2, 1]
    data['local_anchor'][0, 1, 1, 1] = 2
    data['sign'][:] = sign
    data['velocity'][0, 1, 0] = 1
    result = run(**data)
    lever = -2 - 2 * sign
    mass = 1 / (1 + lever**2)
    _check(result.effective_mass, [mass])
    _check(result.velocity[:, 1, 0], [1 - mass])
    _check(result.omega[:, 1, 2], [-mass * lever])
    _check(result.impulse, [[0, mass]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_release_and_accumulation(dtype):
    data = _scene(dtype, 5)
    data['backlash'][:] = [0.25, 0.5]
    data['xpos'][:, 3, 0] = [-0.25, 0.5, 0, -0.5, 0.75]
    data['velocity'][:, 3, 0] = [1, -4, 8, -1, 1]
    data['impulse'][:] = [0.5, 0.5]
    result = run(**data)
    np.testing.assert_array_equal(result.active, [[1, 0], [0, 1], [0, 0], [1, 0], [0, 1]])
    _check(result.impulse, [[0.3, 0], [0, 0], [0, 0], [0.75, 0], [0, 0.75]])
    _check(result.velocity[:, 3, 0], [0.8, -3.5, 8, -0.75, 0.75])
    _check(result.residual, [0, -1.5, 8, 0, 0])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_no_response(dtype):
    data = _scene(dtype, 3)
    data['omega'][:, 1, 2] = 2
    data['velocity'][:, 3, 0] = -1
    data['inv_mass'][0] = data['inv_inertia'][0] = 0
    data['valid'][1] = False
    data['dt'][1] = 0
    data['xquat'][2, 1] = [0, 1, 0, 0]
    data['impulse'][:] = 1
    result = run(**data)
    assert result.no_response.all()
    assert not result.impulse.any() and not result.effective_mass.any()
    for key in ('velocity', 'omega', 'xpos', 'xquat'):
        assert getattr(result, key).tobytes() == data[key].tobytes()
    _check(result.velocity_error, [-5, -5, -1])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_reversal_free_travel(dtype):
    data = _scene(dtype)
    data['pitch'][:] = 1
    data['backlash'][:] = [0.25, 0.2]
    data['xpos'][0, 3, 0] = -0.25
    data['omega'][0, 1, 2] = 1
    data['velocity'][0, 3, 0] = -1
    engaged = run(**data)
    _check(engaged.impulse, [[1, 0]])
    data.update(xpos=engaged.xpos, xquat=engaged.xquat, velocity=engaged.velocity, omega=engaged.omega)
    data['omega'][0, 1, 2] = -1
    for frame in range(5):
        result = run(**data)
        _check(result.coordinate, [[-frame / 8, -0.25]], steps=frame + 1)
        np.testing.assert_array_equal(result.active, [[frame == 0, frame == 4]])
        if frame < 4:
            assert not result.impulse.any()
            assert result.velocity[0, 3, 0] == 0
        else:
            _check(result.impulse, [[0, 0.525]], steps=5)
            _check(result.xpos[:, 3, 0], [-0.25 - 0.525 / 8], steps=5)
        data.update(xpos=result.xpos, xquat=result.xquat, velocity=result.velocity, omega=result.omega,
                    angle=result.coordinate[:, 0], impulse=result.impulse)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_cross_turn(dtype):
    data = _scene(dtype)
    data['backlash'][:] = 30
    data['angle'][:] = 3
    data['omega'][0, 1, 2] = 2
    data['xquat'][0, 1] = [np.cos(1.5), 0, 0, np.sin(1.5)]
    for frame in range(8):
        result = run(**data)
        _check(result.coordinate[:, 0], [3 + frame / 4], steps=frame + 1)
        data.update(xquat=-result.xquat, angle=result.coordinate[:, 0])


STATE = ('velocity', 'omega', 'xpos', 'xquat')
BOUND = 16 * np.finfo(np.float32).eps


def _compiled(data, expected, folder, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.constraint.maximal.maximal_rack_joint import kernel as rack

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    from tests.support import compiled

    count, bodies = data['xpos'].shape[:2]
    kernel = rack.build(nbody=bodies, body_id=data['body_id'])
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    assert kernel.writes == expected._fields
    batches = []
    for index, args in enumerate(kernel.batches(SimpleNamespace(nenv=count, **data))):
        directory = folder / str(index)
        directory.mkdir(parents=True)
        neff, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(directory),
                                              simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        batches.append(outputs)
    assert len(batches) == (count + 127) // 128
    result = []
    for chunks, target in zip(zip(*batches, strict=True), expected, strict=True):
        values = np.concatenate(chunks).reshape(-1, *target.shape[1:])[:count]
        if target.dtype == bool:
            np.testing.assert_array_equal(values, target.astype(np.int32), strict=True)
            values = values.astype(bool)
        result.append(values)
    return rack.RackJointResult(*result)


def _compare(data, actual, expected):
    assert actual._fields == expected._fields
    limits = data['backlash'].astype(np.float64)
    depth = np.column_stack((-expected.position_error, expected.position_error)) - limits
    near = np.count_nonzero(abs(depth) < BOUND * (limits + 1))
    assert near <= .01 * depth.size
    frozen = expected.no_response[:, None] | ((data['inv_mass'] == 0) & ~(data['inv_inertia'] != 0).any((2, 3)))
    for name, target in expected._asdict().items():
        values = getattr(actual, name)
        assert values.shape == target.shape and values.dtype == target.dtype
        if target.dtype == bool:
            np.testing.assert_array_equal(values, target, strict=True)
            continue
        if name in STATE:
            assert values[frozen].tobytes() == data[name][frozen].tobytes()
        if name in ('impulse', 'effective_mass'):
            assert not values[expected.no_response].any()
        exact = target.astype(np.float64)
        ratios = abs(values.astype(np.float64) - exact) / (BOUND * (abs(exact) + 1))
        assert ratios.max() <= 1, name


@pytest.fixture
def check(level, tmp_path, monkeypatch):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.constraint.maximal.maximal_rack_joint import kernel as rack

    frame = 0

    def execute(data, baseline=None):
        nonlocal frame
        expected = reference(**(data if baseline is None else baseline))
        if level == 'level1':
            with _testing.simulator_only():
                actual = rack.run(**data)
        else:
            actual = _compiled(data, expected, tmp_path / str(frame), monkeypatch)
        _compare(data, actual, expected)
        frame += 1
        return actual, expected

    return execute


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['level1', pytest.param('level2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('sign', [-1, 1])
def test_signed_pitch(check, sign):
    data = _scene(np.float32)
    data['sign'][:] = sign
    data['omega'][0, 1, 2] = 3
    data['backlash'][:] = .25
    data['reference'][:] = sign * .5
    result, _ = check(data)
    assert result.velocity_error.item() == -6 * sign
    assert abs(result.velocity[0, 3, 0] - sign * 1.25) <= BOUND
    assert abs(result.omega[0, 1, 2] - .5) <= BOUND


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['level1', pytest.param('level2', marks=pytest.mark.compiled)])
def test_flank_limits_and_release(check):
    data = _scene(np.float32, 128)
    data['backlash'][:] = [.25, .5]
    data['xpos'][:, 3, 0] = np.linspace(-1, 1, 128)
    data['xpos'][:3, 3, 0] = [-.25, .5, 0]
    data['velocity'][:, 3, 0] = np.linspace(-2, 2, 128)
    data['velocity'][:3, 3, 0] = [1, -4, 8]
    data['impulse'][:] = .5
    result, _ = check(data)
    np.testing.assert_array_equal(result.active[:3], [[1, 0], [0, 1], [0, 0]])
    assert np.max(abs(result.impulse[:3] - [[.3, 0], [0, 0], [0, 0]])) <= BOUND


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['level1', pytest.param('level2', marks=pytest.mark.compiled)])
def test_shared_tip(check):
    data = _scene(np.float32, 7)
    data['body_id'][1] = [2, 1]
    data['sign'][::2] = -1
    data['local_anchor'][:, 1, 1, 1] = 2
    data['velocity'][:, 1, 0] = 1
    data['reference'][:] = -.5
    data['backlash'][:] = .25
    data['impulse'][:] = [.4, .1]
    result, _ = check(data)
    target = 1 / (1 + (-2 - 2 * data['sign'])**2)
    assert np.max(abs(result.effective_mass - target)) <= BOUND


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['level1', pytest.param('level2', marks=pytest.mark.compiled)])
def test_cancelled_row_and_bilateral_contact(check):
    data = _scene(np.float32, 128)
    for name in (*STATE, 'inv_mass', 'inv_inertia'):
        data[name] = data[name][:, :2].copy()
    data['body_id'][1] = [0, 1]
    data['inv_mass'][::2, 1] = 0
    data['local_anchor'][:, 1, 1, 1] = 2
    data['sign'][:] = -1
    data['velocity'][:, 1, 0] = 1
    data['omega'][:, 1, 2] = .5
    data['reference'][:] = np.arange(128) / 128 - .5
    data['reference'][[64, 65]] = [.25, 0]
    data['impulse'][:] = [.5, .25]
    result, _ = check(data)
    np.testing.assert_array_equal(result.no_response, np.arange(128) % 2 == 0)
    assert result.active[65].all()
    assert np.max(abs(result.impulse[65] - [0, .75])) <= BOUND


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['level1', pytest.param('level2', marks=pytest.mark.compiled)])
def test_no_response_and_fixed(check):
    data = _scene(np.float32, 7)
    data['inv_mass'][0] = data['inv_inertia'][0] = 0
    data['valid'][1] = False
    data['dt'][1] = 0
    data['xquat'][2, 1] = [0, 1, 0, 0]
    data['angle'][2] = 4
    data['xquat'][3, 1] = [0, 0, 0, -1]
    data['inv_mass'][4, 1] = 0
    data['inv_inertia'][5, 3] = 0
    data['velocity'][:, :, 0] = [-.5, -0., .25, 1]
    data['omega'][:, :, 2] = [.25, 2, .5, -0.]
    data['impulse'][:] = .5
    data['reference'][:] = .75
    data['backlash'][:] = [.25, .5]
    result, _ = check(data)
    np.testing.assert_array_equal(result.no_response, [True, True, True, False, False, False, False])
    assert result.coordinate[2, 0] == 4
    assert result.coordinate[3, 0] == np.float32(np.pi)


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['level1', pytest.param('level2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('pair', [(2, 3), (1, 0)])
def test_mixed_tail(check, pair):
    data = _scene(np.float32, 129)
    data['body_id'][1] = pair
    rng = np.random.default_rng(122)
    for name in ('xpos', 'velocity', 'omega', 'local_anchor', 'reference'):
        data[name][:] = rng.uniform(-.75, .75, data[name].shape)
    for name in ('xquat', 'local_axis'):
        vectors = rng.normal(size=data[name].shape)
        if name == 'xquat':
            vectors[..., 0] = 3
        data[name][:] = vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)
    data['pitch'][:] = rng.uniform(.3, 1.5, 129)
    data['sign'][::2] = -1
    data['backlash'][:] = [.15, .23]
    data['impulse'][:] = rng.uniform(0, .5, (129, 2))
    data['inv_mass'][:] = rng.uniform(.5, 1.5, (129, 4))
    factor = rng.normal(size=data['inv_inertia'].shape) / 3
    data['inv_inertia'][:] = factor @ factor.swapaxes(-1, -2) + np.eye(3)
    data['valid'][5::9] = False
    data['inv_mass'][3::6, 1] = data['inv_inertia'][3::6, 1] = 0
    data['xpos'][-1] += .25
    result, _ = check(data)
    assert result.active.any(axis=0).all() and (~result.active.any(axis=1)).any()


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['level1', pytest.param('level2', marks=pytest.mark.compiled)])
def test_reversal_and_unwrap(check):
    data = _scene(np.float32, 2)
    data['pitch'][:] = 1
    data['backlash'][:] = [[.25, .2], [30, 30]]
    data['xpos'][0, 3, 0] = -.3125
    data['velocity'][0, 3, 0] = -1
    data['omega'][:, 1, 2] = [1, 2]
    data['angle'][1] = 3
    data['xquat'][1, 1] = [np.cos(1.5), 0, 0, np.sin(1.5)]
    baseline = {name: value.copy() for name, value in data.items()}
    for frame in range(6):
        result, expected = check(data, baseline)
        np.testing.assert_array_equal(result.active[0], [frame < 2, frame == 5])
        assert abs(result.coordinate[1, 0] - (3 + frame / 4)) <= BOUND * (4 + frame / 4)
        if 1 < frame < 5:
            assert not result.impulse[0].any()
        if frame == 5:
            assert result.impulse[0, 1] > 0
        for inputs, output in ((data, result), (baseline, expected)):
            inputs.update({name: getattr(output, name).copy() for name in STATE})
            inputs['angle'] = output.coordinate[:, 0].copy()
            inputs['xquat'][1] *= -1
            if frame == 0:
                inputs['omega'][0, 1, 2] = -1
