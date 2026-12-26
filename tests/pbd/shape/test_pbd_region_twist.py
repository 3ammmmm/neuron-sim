"""Independent quaternion fits, twist differentials and XPBD checks, then all resident results compared with
the independent float32 SVD implementation.
"""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.pbd.shape.pbd_region_twist.reference import pbd_region_twist
from neuron_sim.pbd.shape.pbd_region_twist.reference import RegionTwist
from neuron_sim.pbd.shape.pbd_region_twist.reference import pbd_region_twist as reference

CASES = ('swing', 'upper', 'lower', 'branch', 'overlap', 'fixed', 'antipodal', 'line', 'missing',
         'planar', 'reflection', 'prediction', 'locked', 'tail129', 'zero_rounds', 'half_turn',
         'nonunique', 'tie_even', 'within_step')
MEMBERS = np.array([[True] * 5 + [False] * 4, [False] * 4 + [True] * 5])


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _check(actual, expected, scale=None):
    reference = np.asarray(expected, float)
    assert actual.shape == reference.shape and np.isfinite(actual).all()
    bound = 16 * np.finfo(actual.dtype).eps * (1 + (abs(reference) if scale is None else scale))
    ratio = np.max(abs(actual.astype(float) - reference) / bound)
    assert ratio <= 1, ratio


def _unit(vector):
    return vector / np.linalg.norm(vector, axis=-1, keepdims=True)


def _rotate(quat, points):
    vector = quat[..., None, 1:]
    return points + 2 * np.cross(vector, np.cross(vector, points) + quat[..., None, :1] * points)


def _turn(axis, angle):
    return np.r_[np.cos(angle / 2), np.sin(angle / 2) * _unit(np.asarray(axis, float))]


def _reference_case(dtype, count=1):
    ring = np.array([[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]], dtype)
    rest = np.tile(ring, (count, 2, 1))
    shape = rest.shape[:2]
    return dict(timestep=0.5, position=rest.copy(), velocity=np.zeros_like(rest), acceleration=np.zeros_like(rest),
                mass=np.ones(shape, dtype), rest_position=rest, membership=np.repeat(np.eye(2, dtype=bool), 4, axis=1),
                fixed=np.zeros(shape, bool), valid=np.ones(shape, bool),
                axis=np.tile(np.array([0, 0, 2], dtype), (count, 1)),
                lower=np.full(count, -0.25, dtype), upper=np.full(count, 0.5, dtype), compliance=np.zeros(count, dtype),
                previous_angle=np.full(count, np.nan, dtype), history_valid=np.zeros(count, bool), iterations=0)


def _run(data):
    snapshots = {key: value.copy() for key, value in data.items() if isinstance(value, np.ndarray)}
    result = pbd_region_twist(**data)
    for key, value in snapshots.items():
        np.testing.assert_array_equal(data[key], value, strict=True)
    for name, field in zip(result._fields, result, strict=True):
        assert field.dtype == (bool if name in ('history_valid', 'no_response') else data['position'].dtype)
        assert np.isfinite(field).all()
    fixed = data['fixed'] & data['valid']
    for field in result[:2]:
        assert field[fixed].tobytes() == data['position'][fixed].tobytes()
        np.testing.assert_array_equal(field[~data['valid']], 0)
    np.testing.assert_array_equal(result.velocity[fixed | ~data['valid']], 0)
    return result


def _reference(data, env, points, with_gradient=False):
    """Minimize squared quaternion residuals q*rest - current*q."""
    quats = []
    fits = []
    for mask in data['membership']:
        nodes = mask & data['valid'][env]
        mass = data['mass'][env, nodes].astype(float)
        rest = data['rest_position'][env, nodes].astype(float)
        rest -= np.average(rest, axis=0, weights=mass)
        current = points[nodes].astype(float)
        current -= np.average(current, axis=0, weights=mass)
        residual = np.zeros((len(mass), 4, 4))
        residual[:, 0, 1:] = current - rest
        residual[:, 1:, 0] = rest - current
        residual[:, 1:, 1:] = np.cross((rest + current)[:, None], np.eye(3))
        system = np.einsum('nij,nik,n->jk', residual, residual, mass)
        quats.append(np.linalg.eigh(system)[1][:, 0])
        fits.append((nodes, mass, rest, current))
    left, right = quats
    vector = left[0] * right[1:] - right[0] * left[1:] - np.cross(left[1:], right[1:])
    axis = _unit(data['axis'][env].astype(float))
    angle = 2 * np.arctan2(vector @ axis, left @ right)
    angle = (angle + np.pi) % (2 * np.pi) - np.pi
    if not with_gradient:
        return angle
    scalar = left @ right
    axial = vector @ axis
    torque = (scalar * (scalar * axis + np.cross(vector, axis)) + axial * vector) / (scalar**2 + axial**2)
    world = _rotate(left, torque)[0]
    gradient = np.zeros_like(points, dtype=float)
    for sign, quat, (nodes, mass, rest, current) in zip((-1, 1), quats, fits, strict=True):
        arms = _rotate(quat, rest)
        system = sum(weight * ((arm @ point) * np.eye(3) - np.outer(point, arm))
                     for weight, arm, point in zip(mass, arms, current, strict=True))
        gradient[nodes] += sign * mass[:, None] * np.cross(np.linalg.solve(system, world), arms)
    return angle, gradient


@pytest.mark.parametrize('swing,twist', [(0, 1.3), (0, -2.6), (1.7, 0), (-1.1, 2.3), (0.8, -1.2)])
def test_material_axis(dtype, swing, twist):
    data = _reference_case(dtype)
    data['axis'][0] = [2, -3, 4]
    points = data['position'][0]
    twisted = _rotate(_turn(data['axis'][0], twist), points[4:])
    points[4:] = _rotate(_turn([3, 2, 0], swing), twisted)
    points[:] = _rotate(_turn([1, -3, 2], 2.1), points) + [0.5, 0, -0.25]
    if not twist:
        data['iterations'] = 3
    result = _run(data)
    assert result.history_valid.all() and not result.no_response.any()
    _check(result.angle, [twist])
    np.testing.assert_array_equal(result.position, data['position'])
    np.testing.assert_array_equal(result.multiplier, 0)
    data['axis'] *= -1
    _check(_run(data).angle, [-twist])


@pytest.mark.parametrize('direction', [-1, 1])
def test_multiturn_history(dtype, direction):
    data = _reference_case(dtype)
    for angle in direction * np.arange(2.75, 15, 0.75):
        data['position'][0, 4:] = _rotate(_turn([0, 0, 1], angle), data['rest_position'][0, 4:])
        result = _run(data)
        _check(result.angle, [angle])
        data.update(previous_angle=result.angle, history_valid=result.history_valid)
    data['history_valid'][:] = False
    _check(_run(data).angle, [_reference(data, 0, data['position'][0])])


@pytest.mark.parametrize('angle,limit', [(3.4, 3.2), (-3.4, -3.2)])
def test_limit_uses_unwrapped_angle(dtype, angle, limit):
    data = _reference_case(dtype)
    data['position'][0, 4:] = _rotate(_turn([0, 0, 1], angle), data['position'][0, 4:])
    data['history_valid'][:] = True
    data['previous_angle'][:] = np.sign(angle) * 3
    data['lower'][:] = -3.2
    data['upper'][:] = 3.2
    data['iterations'] = 1
    result = _run(data)
    _check(result.multiplier, [2 * (limit - angle)])
    _check(result.angle, [angle + 2 * np.arctan((limit - angle) / 2)])


def test_projection_crosses_branch_without_prior(dtype):
    data = _reference_case(dtype)
    data['position'][0, 4:] = _rotate(_turn([0, 0, 1], 3), data['position'][0, 4:])
    data['lower'][:] = 3.5
    data['upper'][:] = 4
    data['iterations'] = 1
    result = _run(data)
    _check(result.angle, [3 + 2 * np.arctan(0.25)])
    _check(result.multiplier, [1])


def test_nonunique_reflected_fit(dtype):
    data = _reference_case(dtype)
    tetrahedron = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype)
    data['rest_position'][:, :4] = tetrahedron
    data['position'][:, :4] = -tetrahedron
    data['iterations'] = 1
    data['lower'][:] = 0.25
    result = _run(data)
    assert result.no_response.all() and not result.history_valid.any()
    np.testing.assert_array_equal(result.position, data['position'])
    np.testing.assert_array_equal(result.gradient, 0)


@pytest.mark.parametrize('angle,compliance,rounds', [(1.2, 0, 1), (-1.1, 0.125, 4), (1.5, 0.25, 3), (0, 0, 2)])
@pytest.mark.parametrize('anchored', [True, False])
def test_ring_projection(dtype, angle, compliance, rounds, anchored):
    data = _reference_case(dtype)
    data['fixed'][:, :4] = anchored
    data['compliance'][:] = compliance
    data['iterations'] = rounds
    data['position'][0, 4:] = _rotate(_turn([0, 0, 1], angle), data['position'][0, 4:])
    points = data['position'].astype(float)
    impulse = 0.0
    alpha = compliance / data['timestep'] ** 2
    for _ in range(rounds):
        phase = np.arctan2(points[0, ::4, 1], points[0, ::4, 0])
        twist = phase[1] - phase[0]
        radius2 = points[0, 4] @ points[0, 4]
        change = (np.clip(twist, -0.25, 0.5) - twist - alpha * impulse) / ((2 - anchored) / (4 * radius2) + alpha)
        impulse += change
        tangent = np.cross([0, 0, 1], points) / (4 * radius2)
        if not anchored:
            points[:, :4] -= change * tangent[:, :4]
        points[:, 4:] += change * tangent[:, 4:]
    result = _run(data)
    _check(result.position, points)
    _check(result.angle, [_reference(data, 0, points[0])])
    _check(result.multiplier, [impulse])
    _check(result.velocity, (points - data['position']) / data['timestep'])


@pytest.mark.parametrize('shared', [False, True])
def test_nodal_difference_and_projection(dtype, shared):
    data = _reference_case(dtype)
    rng = np.random.default_rng(8302)
    if shared:
        data['membership'][0, 4] = data['membership'][1, 1] = True
    data['rest_position'][:] = rng.normal(size=(1, 8, 3))
    data['position'][:] = data['rest_position'] + rng.normal(scale=0.3, size=(1, 8, 3))
    data['axis'][:] = [-2, 1, 3]
    data['mass'][:] = rng.uniform(0.5, 2, size=8)
    data['velocity'][:] = rng.normal(scale=0.2, size=(1, 8, 3))
    data['acceleration'][:] = 0.125
    data['fixed'][:, [0, 6]] = True
    data['lower'][:] = data['upper'][:] = 0.75
    data['compliance'][:] = 0.0625
    points = data['position'][0].astype(float)
    moving = ~data['fixed'][0]
    points[moving] += 0.5 * (data['velocity'][0, moving].astype(float) + 0.0625)
    initial = _run(data)
    _check(initial.predicted_position[0], points)
    angle, gradient = _reference(data, 0, points, with_gradient=True)
    _check(initial.angle, [angle])
    _check(initial.gradient[0], gradient)
    step = np.finfo(float).eps ** 0.2
    for index in np.ndindex(points.shape):
        shift = np.zeros_like(points)
        shift[index] = step
        samples = [_reference(data, 0, points + factor * shift) for factor in (-2, -1, 1, 2)]
        difference = np.dot(samples, [1, -8, 8, -1]) / (12 * step)
        error = abs(float(initial.gradient[0][index]) - difference)
        assert error <= 16 * (np.finfo(float).eps / step + np.finfo(dtype).eps)
    data['iterations'] = 1
    result = _run(data)
    weighted = gradient * (moving / data['mass'][0].astype(float))[:, None]
    impulse = (0.75 - angle) / ((weighted * gradient).sum() + 0.25)
    expected = points + weighted * impulse
    _check(result.multiplier, [impulse])
    _check(result.position[0], expected)
    final_angle, final_gradient = _reference(data, 0, expected, with_gradient=True)
    _check(result.angle, [final_angle])
    _check(result.gradient[0], final_gradient)
    _check(result.velocity[0], (expected - data['position'][0]) / data['timestep'])


def test_haar_mixed_batch(dtype):
    data = _reference_case(dtype, 129)
    rng = np.random.default_rng(8301)
    quats = _unit(rng.normal(size=(129, 2, 4)))
    points = data['position'].reshape(129, 2, 4, 3)
    points[:] = _rotate(quats, points)
    data['axis'][:] = rng.normal(size=(129, 3))
    data['fixed'][::4, :4] = True
    data['fixed'][::11] = True
    data['history_valid'][::3] = True
    data['previous_angle'][::3] = rng.uniform(-12, 12, size=43)
    data['valid'][::13, 2:4] = False
    data['position'][~data['valid']] = np.nan
    result = _run(data)
    regular = np.arange(129) % 13 != 0
    np.testing.assert_array_equal(result.history_valid, regular)
    np.testing.assert_array_equal(result.no_response, ~regular | data['fixed'].all(-1))
    expected = np.zeros(129)
    for env in np.flatnonzero(regular):
        principal = _reference(data, env, data['position'][env])
        if data['history_valid'][env]:
            prior = float(data['previous_angle'][env])
            principal = prior + (principal - prior + np.pi) % (2 * np.pi) - np.pi
        expected[env] = principal
    _check(result.angle, expected)


def test_mixed_projection(dtype):
    data = _reference_case(dtype, 129)
    rng = np.random.default_rng(8303)
    points = data['position']
    for env, pair in enumerate(points):
        twist = (1.3, -0.9, 0.1)[env % 3]
        pair[4:] = _rotate(_turn([0, 0, 1], twist), pair[4:])
        pair[4:] = _rotate(_turn([1, 2, 0], 0.8), pair[4:])
    points[:] = _rotate(_unit(rng.normal(size=(129, 4))), points)
    data['iterations'] = 1
    data['mass'][:] = rng.uniform(0.75, 2, size=(129, 8))
    data['compliance'][:] = rng.uniform(0.05, 0.5, size=129)
    data['fixed'][::5, 4:] = True
    data['fixed'][::7, :4] = True
    data['valid'][::11, :2] = False
    data['valid'][1::11, 7] = False
    for field in ('mass', 'position', 'rest_position', 'velocity', 'acceleration'):
        data[field][~data['valid']] = np.nan
    projected = np.where(data['valid'][..., None], points, 0).astype(float)
    predicted = projected.copy()
    multipliers = np.zeros(129)
    angles = np.zeros(129)
    regular = np.arange(129) % 11 != 0
    mobile = data['valid'] & ~data['fixed']
    for env in np.flatnonzero(regular & mobile.any(-1)):
        angle, gradient = _reference(data, env, projected[env], with_gradient=True)
        nodes = mobile[env]
        weighted = gradient[nodes] / data['mass'][env, nodes, None].astype(float)
        response = np.sum(gradient[nodes] * weighted)
        residual = np.clip(angle, -0.25, 0.5) - angle
        multipliers[env] = residual / (response + float(data['compliance'][env]) / data['timestep']**2)
        projected[env, nodes] += multipliers[env] * weighted
    for env in np.flatnonzero(regular):
        angles[env] = _reference(data, env, projected[env])
    result = _run(data)
    np.testing.assert_array_equal(result.history_valid, regular)
    np.testing.assert_array_equal(result.no_response, ~regular | ~mobile.any(-1))
    unchanged = multipliers == 0
    np.testing.assert_array_equal(result.position[unchanged], predicted[unchanged])
    np.testing.assert_array_equal(result.multiplier[unchanged], 0)
    _check(result.angle, angles)
    _check(result.multiplier, multipliers)
    _check(result.position, projected)
    _check(result.velocity, (projected - predicted) / data['timestep'],
           (abs(projected) + abs(predicted)) / data['timestep'])


def test_half_turn_and_locked_limit(dtype):
    data = _reference_case(dtype)
    data['position'][:, 4:] *= -1
    data['lower'][:] = data['upper'][:] = np.pi
    data['iterations'] = 2
    result = _run(data)
    np.testing.assert_array_equal(result.angle, data['lower'])
    np.testing.assert_array_equal(result.position, data['position'])
    np.testing.assert_array_equal(result.multiplier, 0)


@pytest.mark.parametrize('mode', ['line', 'empty', 'reversed', 'identical', 'fixed'])
def test_no_response_and_reset(dtype, mode):
    data = _reference_case(dtype)
    data['iterations'] = 2
    data['previous_angle'][:] = 6.1
    data['history_valid'][:] = True
    if mode == 'line':
        data['position'][:, :4, 1] = 0
    elif mode == 'empty':
        data['membership'][1] = False
    elif mode == 'reversed':
        data['position'][:, 4:, 1] *= -1
    elif mode == 'identical':
        data['membership'][1] = data['membership'][0]
    else:
        data['fixed'][:] = True
    result = _run(data)
    assert result.no_response.all()
    np.testing.assert_array_equal(result.position, data['position'])
    np.testing.assert_array_equal(result.multiplier, 0)
    tracked = mode in ('identical', 'fixed')
    assert result.history_valid.item() == tracked
    _check(result.angle, [2 * np.pi if tracked else 0])
    if not tracked:
        np.testing.assert_array_equal(result.gradient, 0)
        fresh = _reference_case(dtype)
        fresh.update(previous_angle=result.angle, history_valid=result.history_valid)
        _check(_run(fresh).angle, [0])


@pytest.mark.parametrize('field,value', [('axis', 0), ('mass', 0), ('compliance', -1), ('lower', 1),
                                         ('history_valid', True), ('upper', np.nan)])
def test_invalid_input(dtype, field, value):
    data = _reference_case(dtype)
    data[field][:] = value
    with pytest.raises(ValueError):
        pbd_region_twist(**data)


def _kernel_case(count):
    rng = np.random.default_rng(183)
    ring = np.array([[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]], np.float32)
    rest = np.tile(np.vstack((ring, np.zeros((1, 3), np.float32), ring)), (count, 1, 1))
    points = rest.copy()
    mass = np.ones(points.shape[:2], np.float32)
    valid = np.ones(mass.shape, bool)
    fixed = np.zeros(mass.shape, bool)
    axis = np.tile(np.array([0., 0., 2.], np.float32), (count, 1))
    velocity, acceleration = np.zeros_like(points), np.zeros_like(points)
    upper = np.full(count, .4, np.float32)
    lower = -upper
    compliance = np.zeros(count, np.float32)
    previous = np.full(count, np.nan, np.float32)
    history = np.zeros(count, bool)
    labels = []
    for env in range(count):
        label = CASES[env % 13] if env != 128 else 'tail129'
        labels.append(label)
        twist = rng.uniform(.7, 1.45)
        if label == 'lower':
            twist *= -1
        if label == 'branch':
            twist = 3.08 if env % 2 else -3.08
            lower[env], upper[env] = -7, 7
        cosine, sine = np.cos(twist), np.sin(twist)
        points[env, 5:] = ring @ [[cosine, sine, 0], [-sine, cosine, 0], [0, 0, 1]]
        if label == 'swing':
            points[env, 5:] = ring @ [[1, 0, 0], [0, cosine, sine], [0, -sine, cosine]]
        elif label in ('overlap', 'prediction', 'tail129', 'locked'):
            rest[env] += rng.normal(0, .22, (9, 3))
            points[env] += rng.normal(0, .17, (9, 3))
            mass[env] = rng.uniform(.75, 1.5, 9)
            axis[env] += rng.normal(0, .4, 3)
            compliance[env] = rng.uniform(.02, .15)
            fixed[env, 1] = True
            if label == 'locked':
                lower[env] = upper[env] = -.2
            if label == 'prediction':
                velocity[env], acceleration[env] = rng.normal(0, .1, (2, 9, 3))
                valid[env, 6] = False
                points[env, 6] = rest[env, 6] = mass[env, 6] = np.nan
        elif label == 'fixed':
            fixed[env] = True
            points[env, 0, 1] = -0.
        elif label == 'antipodal':
            points[env, 5:] = ring * [1, -1, 1]
        elif label == 'line':
            points[env, :5, 1:] = 0
        elif label == 'missing':
            valid[env, :3] = False
        elif label == 'reflection':
            rest[env, :4, 2] = [.2, -.2, .2, -.2]
            points[env, :4] = rest[env, :4] * [1, 1, -1]
        elif label == 'planar':
            fixed[env, :5] = True
            history[env], previous[env] = True, -5.8
            lower[env], upper[env] = -6., -5.7
        if label in ('line', 'missing', 'antipodal'):
            previous[env], history[env] = 6., True
    return SimpleNamespace(nenv=count, timestep=np.full((count, 3), .5, np.float32), position=points,
                           velocity=velocity, acceleration=acceleration, mass=mass, rest_position=rest,
                           fixed=fixed, valid=valid, axis=axis, lower=lower, upper=upper, compliance=compliance,
                           previous_angle=previous, history_valid=history), np.array(labels)


def _execute(data, rounds, launch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.pbd.shape.pbd_region_twist import kernel as pbd_region_twist

    program = pbd_region_twist.build(MEMBERS, rounds)
    assert 0 < program.sbuf_peak <= _conv.CAPACITY
    batches = [launch(program, args) for args in program.batches(data)]
    assert len(batches) == (data.nenv + 127) // 128
    expected = reference(data.timestep[0, 0], data.position, data.velocity, data.acceleration, data.mass,
                         data.rest_position, MEMBERS, data.fixed, data.valid, data.axis, data.lower, data.upper,
                         data.compliance, data.previous_angle, data.history_valid, rounds)
    actual = []
    for chunks, target in zip(zip(*batches, strict=True), expected, strict=True):
        value = np.concatenate(chunks).reshape(-1, *target.shape[1:])[:data.nenv]
        assert value.dtype == (np.int32 if target.dtype == bool else np.float32)
        actual.append(value)
    return RegionTwist(*actual), expected


def _frames(launch):
    from neuron_sim.pbd.shape.pbd_region_twist import kernel as pbd_region_twist

    data, labels = _kernel_case(129)
    actual, expected = _execute(data, 2, launch)
    yield labels, data, actual, expected
    branch = labels == 'branch'
    following = SimpleNamespace(**{key: value[branch].copy() for key, value in vars(data).items() if key != 'nenv'},
                                nenv=int(branch.sum()))
    following.position[:, [5, 7], 1] *= -1
    following.position[:, [6, 8], 0] *= -1
    following.previous_angle = actual.angle[branch]
    following.history_valid = actual.history_valid[branch].astype(bool)
    following.lower[::2], following.upper[::2] = -3.16, 3.16
    extra, _ = _kernel_case(4)
    extra.position[:] = extra.rest_position
    extra.position[0, 5:] *= -1
    extra.lower[0] = extra.upper[0] = np.pi
    tetrahedron = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], np.float32)
    extra.rest_position[1, :4] = tetrahedron
    extra.position[1, :4] = -tetrahedron
    extra.previous_angle[1:3] = [6., 3 * np.pi]
    extra.history_valid[1:3] = True
    extra.lower[2], extra.upper[2] = -15, 15
    cosine, sine = np.cos(3.), np.sin(3.)
    extra.position[3, 5:] = extra.rest_position[3, 5:] @ [[cosine, sine, 0], [-sine, cosine, 0], [0, 0, 1]]
    extra.lower[3], extra.upper[3] = 3.5, 4.
    for name in pbd_region_twist.BINDING.reads:
        setattr(following, name, np.concatenate((getattr(following, name), getattr(extra, name))))
    following.nenv += extra.nenv
    yield np.concatenate((labels[branch], CASES[-4:])), following, *_execute(following, 2, launch)
    single, _ = _kernel_case(1)
    single.axis[0] = [1, 2, 3]
    yield np.array(['zero_rounds']), single, *_execute(single, 0, launch)


@pytest.fixture(scope='module')
def simulated():
    return list(_frames(lambda program, args: program.simulate_batch(*args)))


@pytest.fixture(scope='module')
def compiled(tmp_path_factory):
    from neuron_sim.runtime import conv as _conv

    with pytest.MonkeyPatch.context() as monkey:
        monkey.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkey.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        monkey.setenv('NKI_LNC1_SHARED_HBM', '0')
        from tests.support import compiled

        from tests.support.chip_probe import resources

        compile_neff = compiled._compile_bir_to_neff

        def observe(graph, options, inputs):
            flags = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
            return compile_neff(graph, replace(options, neuronx_cc_args=flags), inputs)

        def launch(program, args):
            folder = tmp_path_factory.mktemp('twist')
            neff, outputs = compiled.compile_trn2(program.function, *args, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
            stats = resources(folder)
            assert neff and stats['neff_bytes'] and 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
            return outputs

        with patch.object(compiled, '_compile_bir_to_neff', observe):
            return list(_frames(launch))


def _compare(frames, label):
    checked = 0
    for labels, data, actual, expected in frames:
        rows = labels == label
        if not rows.any():
            continue
        checked += rows.sum()
        if label == 'branch' and data.history_valid[rows].all():
            assert (np.abs(actual.angle[rows]) > np.pi).all()
        if label == 'overlap':
            assert np.any(actual.gradient[rows, 4] != 0)
        if label == 'tie_even':
            np.testing.assert_array_equal(actual.angle[rows], np.float32(4 * np.pi))
        for name, value, target in zip(expected._fields, actual, expected, strict=True):
            if target.dtype == bool:
                np.testing.assert_array_equal(value[rows], target[rows])
                continue
            assert target.dtype == np.float32 and np.isfinite(value[rows]).all()
            if name in ('predicted_position', 'position', 'velocity'):
                exact = rows[:, None] & (data.fixed | ~data.valid | expected.no_response[:, None])
                np.testing.assert_array_equal(value[exact].view(np.uint32), target[exact].view(np.uint32))
            if name in ('angle', 'gradient', 'multiplier'):
                reset = rows & (expected.no_response if name == 'multiplier' else ~expected.history_valid)
                np.testing.assert_array_equal(value[reset].view(np.uint32), target[reset].view(np.uint32))
            error = np.abs(value[rows].astype(np.float64) - target[rows])
            bound = 16 * np.finfo(np.float32).eps * (np.abs(target[rows].astype(np.float64)) + 1)
            ratio = error / bound
            assert ratio.max() <= 1, (label, name, np.unravel_index(ratio.argmax(), ratio.shape))
    assert checked > 0


@pytest.mark.simulator
@pytest.mark.parametrize('label', CASES)
def test_nki(label, simulated):
    _compare(simulated, label)


@pytest.mark.compiled
@pytest.mark.parametrize('label', CASES)
def test_trn2(label, compiled):
    _compare(compiled, label)
