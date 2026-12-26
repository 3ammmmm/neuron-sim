"""Exercise the same dynamic trajectory inputs in NKI and trn2 BIR simulation."""


import mujoco
import numpy as np
import pytest

from neuron_sim.runtime.loader import put_model
from neuron_sim.sensors.observation.joint_trajectory_view.reference import joint_trajectory_view
from neuron_sim.sensors.observation.joint_trajectory_view.reference import joint_trajectory_view as reference
from tests.support import compiled
from tests.support.chip_probe import resources

CASES = pytest.mark.parametrize('case,count', [
    ('cubic', 1), ('dynamic', 7), ('noncoaxial', 129), ('clamp', 9), ('half_turn', 6),
    ('overshoot', 3), ('short_arc', 3), ('inactive', 7), ('invalid', 8),
])


def _model(case):
    kinds = ('free', 'slide', 'ball', 'hinge')
    if case == 'cubic':
        kinds = ('hinge', 'slide')
    elif case in ('half_turn', 'short_arc', 'overshoot'):
        kinds = ('ball',)
    bodies = ''.join(f'<body><joint type="{kind}"/><geom size=".1"/></body>' for kind in kinds)
    return mujoco.MjModel.from_xml_string(f'<mujoco><worldbody>{bodies}</worldbody></mujoco>')


def _inputs(model, case, count):
    rng = np.random.default_rng(54)
    start = np.tile(model.qpos0, (count, 1)).astype('f')
    end = start.copy()
    left = np.zeros((count, model.nv), 'f')
    right = left.copy()
    active = np.ones(count, bool)
    begin, finish, query = 0., 2., 1.
    if case == 'cubic':
        start[:] = [1, -2]
        end[:] = [9, -18]
        left[:] = [2, -4]
        right[:] = [14, -28]
        query = .5
    elif case == 'half_turn':
        end[:] = [[0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, -1]] * 2
        end[::3, 1:] = [-2**-.5, 2**-.5, 0]
        query = [1, 1, 1, 2, 2, 3]
    elif case == 'overshoot':
        end *= -1
        left[:, 0], right[:, 0] = 8, -8
        query = [.5, 1., 1.5]
    elif case == 'short_arc':
        half = np.array([1.e-7, np.pi - 1.e-5, np.pi + 1.e-5]) / 2
        end[:, 0], end[:, 3] = np.cos(half), np.sin(half)
        left[:], right[:] = [.5, -.25, 0], [0, 1, -.5]
        query = 1.5
    else:
        for row in range(count):
            pose = model.qpos0.copy()
            mujoco.mj_integratePos(model, pose, rng.uniform(-1, 1, model.nv), 1.)
            start[row] = pose
            pose = start[row].astype(float)
            mujoco.mj_integratePos(model, pose, rng.uniform(-1, 1, model.nv), 1.5)
            end[row] = pose
        left[:] = rng.uniform(-1, 1, left.shape)
        right[:] = rng.uniform(-1, 1, right.shape)
        end[::2, 3:7] *= -1
        end[::3, 8:12] *= -1
        begin = rng.uniform(-2, 2, count).astype('f')
        finish = begin + rng.uniform(1, 3, count).astype('f')
        query = begin + (finish - begin) * rng.uniform(.01, .99, count).astype('f')
        if case == 'clamp':
            query[::4], query[1::4] = begin[::4] - 1, begin[1::4]
            query[2::4], query[3::4] = finish[2::4], finish[3::4] + 1
            left[:, 0], right[:, 1] = -0., -0.
        elif case in ('inactive', 'noncoaxial'):
            active[1::5] = False
            query[~active], end[~active] = np.nan, np.inf
            if case == 'inactive':
                start[~active], left[~active] = np.nan, -0.
                finish[~active] = begin[~active]
        elif case == 'invalid':
            finish[:2] = begin[:2] - [0, 1]
            begin[2], finish[3], query[4:6] = np.nan, np.inf, [-np.inf, np.nan]
            begin[6], finish[6] = -3.e38, 3.e38
    return (start, left, end, right, begin, finish, query), active


def _compiled(program, data, folder):
    from nki import _config
    from neuron_sim.runtime import conv as _conv
    compile_trn2 = compiled.namespace()['compile_trn2']
    chunks = []
    for batch, args in enumerate(program.batches(data)):
        path = folder / str(batch)
        path.mkdir(parents=True)
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            _, outputs = compile_trn2(program.function, *args, artifacts_dir=str(path), simulate_compiled=True)
        assert '--target trn2' in (path / 'log-neuron-cc.txt').read_text()
        report = resources(path)
        assert report['instructions']['DMA'] == program.instructions['DMA']
        assert report['neff_bytes'] > 0 and report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        chunks.append(outputs)
    values = {}
    for name, parts in zip(program.writes, zip(*chunks, strict=True), strict=True):
        host = getattr(data, name)
        assert all(part.dtype == host.dtype for part in parts)
        values[name] = np.concatenate(parts)[:data.nenv].reshape(host.shape)
    return data.replace(**values)


def _kernel_check(actual, expected, fixed):
    for _name, value, target in zip(('qpos', 'qvel'), actual, expected, strict=True):
        assert value.shape == target.shape and value.dtype == target.dtype == np.float32
        np.testing.assert_array_equal(value[fixed].view('u4'), target[fixed].view('u4'))
        if fixed.all():
            continue
        rows = np.flatnonzero(~fixed)
        want = target[rows].astype(float)
        error = abs(value[rows] - want)
        ratio = error / ((1 + abs(want)) * (16 * np.finfo(np.float32).eps))
        row, col = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1


def _run(case, count, folder=None):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sensors.observation.joint_trajectory_view import kernel
    from tests.support.kernel_contract_checks import simulator_only
    raw = _model(case)
    model = put_model(raw)
    args, active = _inputs(raw, case, count)
    program = kernel.build(model)
    for frame in range(2 if case == 'dynamic' else 1):
        if frame:
            start, left, end, right, begin, finish, query = args
            args = start, left, end, -right, begin - .25, finish + .5, query[::-1]
        for state in args[:4]:
            state.flags.writeable = False
        data = kernel.bind(model, *args, active=active)
        if folder is None:
            with simulator_only():
                output, info = _conv.run_segment(model, data, kernel.BINDING.segment)
            assert info['executed'] == 'simulator' and info['instructions']['DMA'] == 11 * ((count + 127) // 128)
        else:
            output = _compiled(program, data, folder / str(frame))
        if case == 'invalid':
            np.testing.assert_array_equal(output.valid, np.arange(count) == 7)
            with pytest.raises(ValueError, match='duration'):
                kernel.result(model, output)
            with pytest.raises(ValueError, match='duration'):
                reference(model, *args, active=active)
            active = output.valid.astype(bool)
        else:
            np.testing.assert_array_equal(output.valid, np.ones(count, np.int32), strict=True)
        actual = (output.qpos, output.qvel) if case == 'invalid' else kernel.result(model, output)
        expected = reference(model, *args, active=active)
        begin, finish, query = (np.asarray(value, 'f') for value in args[4:])
        fixed = ~active | (query <= begin) | (query >= finish)
        _kernel_check(actual, expected, fixed)
        if case == 'cubic':
            _kernel_check(actual, (np.array([[1.5, -3]], 'f'), np.array([[.5, -1]], 'f')), fixed)
        for value in actual:
            assert not any(np.shares_memory(value, source) for source in args[:4])


@pytest.mark.simulator
@CASES
def test_nki(case, count):
    _run(case, count)


@pytest.mark.compiled
@CASES
def test_trn2(case, count, tmp_path):
    _run(case, count, tmp_path)


@pytest.mark.simulator
def test_nki_interface():
    from neuron_sim.sensors.observation.joint_trajectory_view import kernel
    from tests.support.kernel_contract_checks import simulator_only
    model = _model('cubic')
    args, active = _inputs(model, 'cubic', 1)
    with simulator_only():
        actual = kernel.joint_trajectory_view(model, *args)
    _kernel_check(actual, reference(model, *args), ~active)
    with pytest.raises(TypeError, match='dtype'):
        kernel.joint_trajectory_view(model, args[0].astype(float), *args[1:])
    with pytest.raises(ValueError, match='shapes'):
        kernel.joint_trajectory_view(model, args[0][:, :1], *args[1:])
    with pytest.raises(ValueError, match='active'):
        kernel.joint_trajectory_view(model, *args, active=active.astype(int))


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


@pytest.fixture(scope="module")
def model():
    return mujoco.MjModel.from_xml_string("""
        <mujoco><worldbody>
          <body><freejoint/><geom size=".1"/></body>
          <body><joint type="slide"/><geom size=".1"/></body>
          <body><joint type="ball"/><geom size=".1"/></body>
          <body><joint type="hinge"/><geom size=".1"/></body>
        </worldbody></mujoco>""")


def _states(model, dtype, count=1):
    pos = np.tile(model.qpos0, (count, 1)).astype(dtype)
    vel = np.zeros((count, model.nv), dtype=dtype)
    return pos, vel, pos.copy(), vel.copy()


def _reference_check(actual, reference, dtype):
    for value, expected in zip(actual, reference, strict=True):
        assert value.dtype == dtype and value.shape == expected.shape
        error = abs(value.astype(np.float64) - expected) / (1 + abs(expected))
        ratio = error.max() / (16 * np.finfo(dtype).eps)
        assert ratio <= 1


def _advance(model, pos, vel, duration):
    result = pos.astype(np.float64)
    mujoco.mj_integratePos(model, result, vel.astype(np.float64), duration)
    return result


def test_line_and_constant_spin(model, dtype):
    start, speed, end, final = _states(model, dtype)
    start[0, [0, 1, 2, 7, 12]] = [1, -2, 3, 4, -5]
    start[0, 3:7] = [0.5, 0.5, -0.5, 0.5]
    speed[:] = final[:] = [[1, 0, -2, 0, -0.75, 0, 0.5, 0.25, 0, 0, 4]]
    end[0] = _advance(model, start[0], speed[0], 2)
    end[:, 3:7] *= -1
    actual = joint_trajectory_view(model, start, speed, end, final, -1, 1, -0.25)
    expected = _advance(model, start[0], speed[0], 0.75)
    _reference_check(actual, (expected[None], speed), dtype)


def test_cubic_not_linear(model, dtype):
    start, speed, end, final = _states(model, dtype)
    coords, dofs = [0, 1, 2, 7, 12], [0, 1, 2, 6, 10]
    scale = np.array([1, -2, 3, -4, 5], dtype=dtype)
    start[:, coords], end[:, coords] = scale, 9 * scale
    speed[:, dofs], final[:, dofs] = 2 * scale, 14 * scale
    actual = joint_trajectory_view(model, start, speed, end, final, 3, 5, 3.5)
    expected, rate = start.copy(), speed.copy()
    elapsed = 0.5
    expected[:, coords] = (1 + 2 * elapsed - 3 * elapsed**2 + 2 * elapsed**3) * scale
    rate[:, dofs] = (2 - 6 * elapsed + 6 * elapsed**2) * scale
    _reference_check(actual, (expected, rate), dtype)


def _curve_reference(model, states, duration, elapsed):
    start, speed, end, final = (state.astype(np.float64) for state in states)
    delta = np.empty(model.nv)
    mujoco.mj_differentiatePos(model, delta, duration, start, end)
    rotations = [(slice(3, 7), slice(3, 6)), (slice(8, 12), slice(7, 10))]
    for quat, omega in rotations:
        derivative = np.empty((3, 3))
        mujoco.mjd_subQuat(end[quat], start[quat], derivative, None)
        final[omega] = derivative @ final[omega]
    quadratic = (3 * delta - 2 * speed - final) / duration
    cubic = (speed + final - 2 * delta) / duration**2
    displacement = elapsed * (speed + elapsed * (quadratic + elapsed * cubic))
    velocity = speed + 2 * elapsed * quadratic + 3 * elapsed**2 * cubic
    for _, omega in rotations:
        derivative = np.empty(9)
        mujoco.mjd_quatIntegrate(displacement[omega], 1, np.empty(9), derivative, np.empty(3))
        velocity[omega] = derivative.reshape(3, 3) @ velocity[omega]
    return _advance(model, start, displacement, 1), velocity


@pytest.mark.parametrize("count", [1, 129])
def test_noncoaxial_curve_derivative(model, dtype, count):
    rng = np.random.default_rng(54)
    states = _states(model, dtype, count)
    start, speed, end, final = states
    for row in range(count):
        start[row] = _advance(model, start[row], rng.uniform(-1, 1, model.nv), 1)
        end[row] = _advance(model, start[row], rng.uniform(-1, 1, model.nv), 1.5)
    speed[:] = rng.uniform(-1, 1, speed.shape)
    final[:] = rng.uniform(-1, 1, final.shape)
    end[::2, 3:7] *= -1
    end[::3, 8:12] *= -1
    begin = rng.uniform(-2, 2, count).astype(dtype)
    finish = begin + rng.uniform(1, 3, count).astype(dtype)
    query = begin + (finish - begin) * rng.uniform(0.01, 0.99, count).astype(dtype)
    active = np.arange(count) % 5 != 1
    query[~active] = np.nan
    end[~active] = np.inf
    final[~active] = np.nan
    expected, rates = start.astype(np.float64), speed.astype(np.float64)
    for row in np.flatnonzero(active):
        duration = float(finish[row]) - float(begin[row])
        elapsed = float(query[row]) - float(begin[row])
        expected[row], rates[row] = _curve_reference(model, [state[row] for state in states], duration, elapsed)
    for state in states:
        state.flags.writeable = False
    with np.errstate(all="raise"):
        actual = joint_trajectory_view(model, *states, begin, finish, query, active=active)
    _reference_check(actual, (expected, rates), dtype)
    for result, source in zip(actual, states[:2], strict=True):
        assert result[~active].tobytes() == source[~active].tobytes()
        assert not any(np.shares_memory(result, state) for state in states)


def test_endpoints_and_clamping(model, dtype):
    start, speed, end, final = _states(model, dtype, 4)
    speed[:] = np.arange(model.nv) - 5
    final[:] = -speed
    end[:, 3:7] = [-0.5, 0.5, 0.5, -0.5]
    end[:, 8:12] = [-1, 0, 0, 0]
    end[:, [0, 7, 12]] = [2, 4, 8]
    pos, vel = joint_trajectory_view(model, start, speed, end, final, 0, 2, [-1, 0, 2, 3])
    end[:, 3:7] *= -1
    end[:, 8:12] *= -1
    assert pos.tobytes() == start[:2].tobytes() + end[2:].tobytes()
    assert vel.tobytes() == speed[:2].tobytes() + final[2:].tobytes()


@pytest.mark.parametrize("sign", [1, -1])
def test_half_turn_tie(model, dtype, sign):
    states = _states(model, dtype)
    states[2][:, 8:12] = [0, 0, sign, 0]
    expected, rate = states[0].astype(float), states[1].astype(float)
    expected[:, 8:12] = [np.sqrt(0.5), 0, np.sqrt(0.5), 0]
    rate[:, 8] = 1.5 * np.pi
    _reference_check(joint_trajectory_view(model, *states, 0, 1, 0.5), (expected, rate), dtype)


def test_same_rotation_with_rates(model, dtype):
    states = _states(model, dtype)
    states[2][:, 3:7] *= -1
    states[1][:, 3], states[3][:, 3] = 8, -8
    expected = states[0].astype(float)
    expected[:, 3:7] = [np.cos(2), np.sin(2), 0, 0]
    _reference_check(joint_trajectory_view(model, *states, 0, 2, 1), (expected, np.zeros_like(states[1])), dtype)


@pytest.mark.parametrize("angle", [1e-7, np.pi - 1e-5, np.pi + 1e-5])
def test_short_arc_with_transverse_rates(model, dtype, angle):
    states = _states(model, dtype)
    states[2][0, 8:12] = [np.cos(angle / 2), 0, 0, np.sin(angle / 2)]
    states[1][0, 7:10] = [0.5, -0.25, 0]
    states[3][0, 7:10] = [0, 1, -0.5]
    expected = _curve_reference(model, [state[0] for state in states], 2, 1.5)
    actual = joint_trajectory_view(model, *states, 0, 2, 1.5)
    _reference_check(actual, tuple(field[None] for field in expected), dtype)


@pytest.mark.parametrize("times", [(1, 1, 1), (2, 1, 0), (np.nan, 1, 0), (0, np.inf, 1), (0, 1, -np.inf)])
def test_invalid_time_only_when_active(model, dtype, times):
    states = _states(model, dtype)
    with pytest.raises(ValueError, match="duration"):
        joint_trajectory_view(model, *states, *times)
    states[0][:] = np.nan
    states[1][:] = -0.0
    actual = joint_trajectory_view(model, *states, *times, active=np.array([False]))
    for result, source in zip(actual, states[:2], strict=True):
        assert result.tobytes() == source.tobytes()


def test_invalid_layout(model, dtype):
    states = _states(model, dtype)
    with pytest.raises(ValueError, match="shapes"):
        joint_trajectory_view(model, *states[:3], states[0], 0, 1, 0.5)
    with pytest.raises(TypeError, match="dtype"):
        joint_trajectory_view(model, *states[:3], states[3].astype(int), 0, 1, 0.5)
    with pytest.raises(ValueError, match="active"):
        joint_trajectory_view(model, *states, 0, 1, 0.5, active=np.array([1]))
