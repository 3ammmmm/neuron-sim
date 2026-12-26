"""Independent polynomial, virtual work and boundary checks for periodic cams, and runtime cam ports in NKI
and in the scheduled trn2 program.
"""

from fractions import Fraction

import numpy as np
import pytest

from neuron_sim.actuation.drives.cam_profile_drive import reference as cam_profile_drive
from neuron_sim.actuation.drives.cam_profile_drive.reference import run as reference
from tests.render.core.test_material_layer_blend import compile_batch

PROFILE = ([0, 0.75, 2, 3.5, 6], [0.25, 0.5, 1, 1, 0.25], [0.375, -0.125, 0, 0, 0.375])


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _polynomial(profile, position):
    angle, lift, slope = profile
    phase = Fraction(float(position)) % angle[-1]
    segment = next(index for index, upper in enumerate(angle[1:]) if phase < upper)
    offset = phase - angle[segment]
    width = angle[segment + 1] - angle[segment]
    constant, linear = lift[segment], slope[segment]
    residual = lift[segment + 1] - constant - linear * width
    change = slope[segment + 1] - linear
    cubic = (width * change - 2 * residual) / width**3
    quadratic = (residual - cubic * width**3) / width**2
    length = constant + linear * offset + quadratic * offset**2 + cubic * offset**3
    moment = linear + 2 * quadratic * offset + 3 * cubic * offset**2
    curvature = 2 * quadratic + 6 * cubic * offset
    return segment, float(length), float(moment), float(curvature)


def _check(dtype, position, speed, acceleration, force, profile=PROFILE, drive=0.8, regen=0.65):
    state = np.broadcast_arrays(*(np.asarray(value, dtype) for value in (position, speed, acceleration, force)))
    tables = [np.asarray(vector, dtype) for vector in profile]
    for value in (*state, *tables):
        value.flags.writeable = False
    with np.errstate(divide='raise', invalid='raise', over='raise'):
        result = cam_profile_drive.run(*state, *tables, drive, regen)
    position, speed, acceleration, force = (value.astype(float) for value in state)
    exact = [[Fraction(float(value)) for value in vector] for vector in tables]
    rows = [_polynomial(exact, value) for value in position.flat]
    interval, length, moment, curvature = np.array(rows).T.reshape(4, *position.shape)
    assert result.interval.dtype == np.int32
    np.testing.assert_array_equal(result.interval, interval)
    drive, regen = (np.asarray(value, dtype).astype(float) for value in (drive, regen))
    velocity = moment * speed
    normal, tangent = curvature * speed**2, moment * acceleration
    power = force * velocity
    shaft_power = np.where(power > 0, power / drive, power * regen)
    torque = np.divide(shaft_power, speed, out=force * moment, where=speed != 0)
    ratios = []

    def compare(actual, expected, scale=None):
        assert actual.dtype == dtype and actual.shape == position.shape
        bound = 16 * float(np.finfo(dtype).eps) * (1 + (abs(expected) if scale is None else scale))
        ratio = np.max(abs(actual.astype(float) - expected) / bound)
        assert ratio <= 1
        ratios.append(ratio)

    compare(result.actuator_length, length)
    compare(result.actuator_moment, moment)
    compare(result.curvature, curvature)
    compare(result.actuator_velocity, velocity)
    compare(result.actuator_acceleration, normal + tangent, abs(normal) + abs(tangent))
    compare(result.drive_torque, torque)
    compare(result.drive_torque * state[1], shaft_power)
    np.testing.assert_array_equal(result.drive_torque[torque == 0], 0)
    return result


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_reference_multiturn(dtype, nenv):
    random = np.random.default_rng(241)
    state = random.uniform(-1.5, 1.5, (4, nenv, 3))
    state[0] *= 50
    _check(dtype, *state, drive=[1, 0.7, 0.9], regen=random.uniform(0.5, 1, (nenv, 1)))


def test_right_intervals_and_closure(dtype):
    knots, lifts, slopes = PROFILE
    result = _check(dtype, np.array(knots) - 12, -2, 1, 3)
    np.testing.assert_array_equal(result.interval, [0, 1, 2, 3, 0])
    np.testing.assert_array_equal(result.actuator_length, lifts)
    np.testing.assert_array_equal(result.actuator_moment, slopes)


def test_seam_both_sides(dtype):
    period = dtype(6)
    positions = [np.nextafter(period, dtype(0)), period, np.nextafter(period, dtype(7)), -0.001, 0.001]
    result = _check(dtype, positions, 1, -1, -2)
    np.testing.assert_array_equal(result.interval, [3, 0, 0, 3, 0])


def test_reference_dwell(dtype):
    result = _check(dtype, [2, 2.7, -3, 15.49], [-2, 0, 1, 4], 3, 5)
    np.testing.assert_array_equal(result.actuator_length, 1)
    for value in result[2:]:
        np.testing.assert_array_equal(value, 0)


def test_interior_extrema(dtype):
    profile = ([0, 2, 4], [0, 0, 0], [1, -1, 1])
    result = _check(dtype, [1, 3], [-3, 2], 4, 6, profile)
    np.testing.assert_array_equal(result.actuator_length, [0.5, -0.5])
    np.testing.assert_array_equal(result.actuator_moment, 0)
    np.testing.assert_array_equal(result.actuator_velocity, 0)
    np.testing.assert_array_equal(result.actuator_acceleration, [-9, 4])


@pytest.mark.parametrize('speed', [-2, 0, 2])
@pytest.mark.parametrize('force', [-4, 0, 4])
def test_reference_power_flow(dtype, speed, force):
    result = _check(dtype, [0, 0.75], speed, 2, force, drive=0.5, regen=0.75)
    if speed == 0:
        np.testing.assert_array_equal(result.drive_torque, np.array([0.375, -0.125]) * force)


def test_virtual_work(dtype):
    profile = ([0, 1, 2, 3, 4], [0, 1, 1, 0, 0], [1, 1, -1, -1, 1])
    result = _check(dtype, [0.25, 0.75, 2.25, 2.75], [-2, 2, -2, 2], 3, -4, profile, 1, 1)
    displacement = np.array([0.25, -0.5, 0.5, -0.25], dtype)
    lift_change = np.array([0.25, -0.5, -0.5, 0.25], dtype)
    np.testing.assert_array_equal(result.drive_torque * displacement, -4 * lift_change)


@pytest.mark.parametrize('profile', [
    ([], [], []), ([0], [0], [0]), ([0, 1], [0], [0, 0]), ([0, 1], [0, 0], [0]),
    ([[0, 1]], [[0, 0]], [[0, 0]]), ([1, 2], [0, 0], [0, 0]),
    ([0, 1, 1], [0, 1, 0], [0, 0, 0]), ([0, 2, 1], [0, 1, 0], [0, 0, 0]),
    ([0, 1], [0, 1], [0, 0]), ([0, 1], [0, 0], [0, 1]),
    ([0, np.inf], [0, 0], [0, 0]), ([0, 1, 2], [0, np.nan, 0], [0, 0, 0]),
    ([0, 1, 2], [0, 1, 0], [0, -np.inf, 0]),
])
def test_bad_profile(dtype, profile):
    idle = np.zeros(1, dtype)
    with pytest.raises(ValueError):
        cam_profile_drive.run(idle, idle, idle, idle, *profile)


@pytest.mark.parametrize('drive, regen', [(0, 1), (1, -1), (1.01, 1), (1, np.nan), (np.inf, 1), (1, [1, 1])])
def test_bad_efficiency_at_rest(dtype, drive, regen):
    idle = np.zeros(1, dtype)
    with pytest.raises(ValueError):
        cam_profile_drive.run(idle, idle, idle, idle, *PROFILE, drive, regen)


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.actuation.drives.cam_profile_drive import kernel as cam
    from tests.support import kernel_contract_checks as _testing

    kernels, programs = {}, {}

    def execute(spec, data):
        if spec not in kernels:
            kernels[spec] = cam.build(spec)
        kernel = kernels[spec]
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        batches = []
        for batch in kernel.batches(data):
            if request.param == 'nki':
                with _testing.simulator_only():
                    outputs = kernel.simulate_batch(*batch)
            elif spec not in programs:
                outputs, programs[spec] = compile_batch(kernel, batch, tmp_path_factory.mktemp('cam'))
            else:
                outputs = programs[spec](batch)
            batches.append(outputs)
        return cam.CamResult(*(np.concatenate(parts).reshape(-1, *data.qpos.shape[1:])[:data.nenv]
                               for parts in zip(*batches, strict=True)))

    return execute


def inputs(position, speed=-2, accel=1, load=3, profile=PROFILE, drive=.8, regen=.65):
    state = np.broadcast_arrays(*(np.asarray(value, np.float32) for value in (position, speed, accel, load)))
    return *state, *profile, drive, regen


def compare(actual, args):
    expected = reference(*args)
    np.testing.assert_array_equal(actual.interval, expected.interval, strict=True)
    for name in expected._fields[1:]:
        observed, target = getattr(actual, name), getattr(expected, name)
        assert observed.dtype == target.dtype == np.float32 and observed.shape == target.shape
        scale = abs(target.astype(float))
        if name == 'actuator_acceleration':
            scale = abs(expected.curvature.astype(float) * args[1].astype(float)**2)
            scale += abs(expected.actuator_moment.astype(float) * args[2])
        error = abs(observed.astype(float) - target)
        ratio = error / (16 * float(np.finfo(np.float32).eps) * (scale + 1))
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, worst, observed[worst], target[worst])


def check(launch, *values, **options):
    from neuron_sim.actuation.drives.cam_profile_drive import kernel as cam

    args = inputs(*values, **options)
    result = launch(*cam.bind(*args))
    compare(result, args)
    return result


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_kernel_multiturn(launch, nenv):
    rng = np.random.default_rng(241)
    state = rng.uniform(-1.5, 1.5, (4, nenv, 3))
    state[0] *= 50
    check(launch, *state, drive=[1, .7, .9], regen=rng.uniform(.5, 1, (nenv, 1)))


def test_knots_and_seams(launch):
    angle, lift, slope = PROFILE
    period = np.float32(angle[-1])
    points = [*np.subtract(angle, 12), np.nextafter(period, 0), period, np.nextafter(period, 7), -.001, .001]
    result = check(launch, points)
    np.testing.assert_array_equal(result.interval, [0, 1, 2, 3, 0, 3, 0, 0, 3, 0])
    np.testing.assert_array_equal(result.actuator_length[:5], lift)
    np.testing.assert_array_equal(result.actuator_moment[:5], slope)


def test_kernel_dwell(launch):
    result = check(launch, [2, 2.7, -3, 15.49], [-2, 0, 1, 4], 3, 5)
    np.testing.assert_array_equal(result.actuator_length, 1.)
    for field in result[2:]:
        np.testing.assert_array_equal(field, 0.)


def test_stationary_points(launch):
    profile = ([0, 2, 4, 6, 8], [0]*5, [1, -1, 1, -1, 1])
    result = check(launch, [1, 3, 5, 7], [-3, 2, 1, -4], 4, 6, profile)
    for field in (result.actuator_moment, result.actuator_velocity, result.drive_torque):
        np.testing.assert_array_equal(field, 0.)


def test_tiny_period(launch):
    unit = 2.**-140
    profile = ([0, unit, 3*unit, 7*unit, 11*unit], [1]*5, [0]*5)
    result = check(launch, [0, unit, -unit, 11*unit, 1., -2.**120], profile=profile)
    np.testing.assert_array_equal(result.actuator_length, 1.)
    for field in result[2:]:
        np.testing.assert_array_equal(field, 0.)


def test_rebind_nonuniform(launch):
    profile = ([0, .4, 1.3, 3, 5.1], [.3, -.1, .1, .2, .3], [.2, .1, -.15, .3, .2])
    points = [0, .4, .7, 1.3, 2.5, -5.1, 5.1, 151.3, -123.7, 2.**90, -2.**126]
    before = check(launch, points)
    after = check(launch, points, profile=profile)
    assert (before.interval != after.interval).any()


@pytest.mark.parametrize('speed', [-2, 0, 2])
def test_kernel_power_flow(launch, speed):
    result = check(launch, [0, .75, 0, .75, 0], speed, 2, [-4, -4, 4, 4, 0], drive=.5, regen=.75)
    assert result.drive_torque[-1] == 0
    if not speed:
        np.testing.assert_array_equal(result.drive_torque, [-1.5, .5, 1.5, -.5, 0])


@pytest.mark.simulator
def test_invalid_lanes(launch):
    from neuron_sim.actuation.drives.cam_profile_drive import kernel as cam

    args = inputs(np.linspace(-7, 7, 11))
    spec, data = cam.bind(*args)
    angle, lift, slope = (table.copy() for table in (data.angle, data.lift, data.slope))
    angle[1, 1] = angle[1, 2]
    angle[2, 3] = .5
    angle[3, 0] = .25
    lift[4, -1] = 2
    slope[5, -1] = -3
    angle[6, -1] = np.inf
    lift[7, 2] = np.nan
    slope[8, 2] = -np.inf
    angle[9, -1] = 0
    for lane in range(1, 10):
        with pytest.raises(ValueError):
            reference(*args[:4], angle[lane], lift[lane], slope[lane])
    result = launch(spec, data.replace(angle=angle, lift=lift, slope=slope))
    np.testing.assert_array_equal(result.interval[1:-1], -1)
    for field in result[1:]:
        np.testing.assert_array_equal(field[1:-1], 0.)
    compare(cam.CamResult(*(field[[0, -1]] for field in result)),
            (*(field[[0, -1]] for field in args[:4]), *args[4:]))


@pytest.mark.simulator
def test_nki_public_run():
    from neuron_sim.actuation.drives.cam_profile_drive import kernel as cam
    from tests.support import kernel_contract_checks as _testing

    args = inputs([0, 1, -2, 3, 4], profile=([0, 2], [1, 1], [.5, .5]))
    with _testing.simulator_only():
        result = cam.run(*args)
    compare(result, args)
    with pytest.raises(ValueError):
        cam.run(*args[:4], [0, 0], *args[5:])
    empty = np.empty(0, np.float32)
    assert not cam.run(*[empty]*4, *PROFILE).interval.size
    with pytest.raises(ValueError):
        cam.run(*[empty]*4, [0, 0], *args[5:])
