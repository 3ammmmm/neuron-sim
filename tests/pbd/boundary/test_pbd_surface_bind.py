"""Independent dense Jacobian replay for moving surface attachments, and full-field comparisons for
sequential attachments on shared faces.
"""

import numpy as np
import pytest

from neuron_sim.pbd.boundary.pbd_surface_bind.reference import pbd_surface_bind
from neuron_sim.pbd.boundary.pbd_surface_bind.reference import pbd_surface_bind as reference


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _case(dtype, nenv=1, count=1):
    rng = np.random.default_rng(1406)
    bindings = np.array([[0, 1, 2, 3], [4, 0, 2, 1], [1, 4, 3, 2]], np.int32)[:count]
    shape = (nenv, 5, 3)
    return dict(timestep=dtype(0.5), position=rng.uniform(-1, 1, shape).astype(dtype),
                velocity=rng.uniform(-1, 1, shape).astype(dtype), acceleration=rng.normal(size=shape).astype(dtype),
                inv_mass=np.tile(np.array([1, 2, 0.5, 4, 1.5], dtype), (nenv, 1)), bindings=bindings,
                weights=np.tile(np.array([0.25, 0.625, 0.125], dtype), (nenv, count, 1)),
                compliance=np.zeros((nenv, count), dtype), constraint_valid=np.ones((nenv, count), bool),
                valid=np.ones(shape[:2], bool), iterations=1)


def _dense(timestep, position, velocity, acceleration, inv_mass, bindings, weights, compliance,
           valid, constraint_valid, iterations):
    dt = float(timestep)
    start = position.astype(float)
    mobile = valid & (inv_mass > 0)
    predicted = np.where(valid[..., None], start, 0)
    predicted[mobile] += dt * (velocity[mobile].astype(float) + dt * acceleration[mobile].astype(float))
    final = predicted.copy()
    anchor = np.zeros(weights.shape)
    multiplier = np.zeros_like(anchor)
    correction = np.zeros((*compliance.shape, 4, 3))
    inactive = np.ones_like(constraint_valid)
    identity = np.eye(3)
    for env, points in enumerate(final):
        mass_matrix = np.diag(np.repeat(np.where(valid[env], inv_mass[env], 0).astype(float), 3))
        constraints = []
        for row, indices in enumerate(bindings):
            if not constraint_valid[env, row] or not valid[env, indices].all():
                continue
            jacobian = np.zeros((3, points.size))
            for node, coefficient in zip(indices, [1, *-weights[env, row]], strict=True):
                jacobian[:, 3 * node:3 * node + 3] = coefficient * identity
            response = jacobian @ mass_matrix @ jacobian.T
            if response.any():
                inactive[env, row] = False
                softness = float(compliance[env, row]) / dt**2
                constraints.append((row, jacobian, response, softness))
        for _ in range(iterations):
            for row, jacobian, response, softness in constraints:
                rhs = -jacobian @ points.ravel() - softness * multiplier[env, row]
                increment = np.linalg.solve(response + softness * identity, rhs)
                displacement = (mass_matrix @ jacobian.T @ increment).reshape(points.shape)
                points += displacement
                correction[env, row] += displacement[bindings[row]]
                multiplier[env, row] += increment
        for row, indices in enumerate(bindings):
            if constraint_valid[env, row] and valid[env, indices].all():
                anchor[env, row] = weights[env, row] @ points[indices[1:]]
    recovered = np.zeros_like(final)
    recovered[mobile] = (final[mobile] - start[mobile]) / dt
    return predicted, final, recovered, anchor, multiplier, correction, inactive


def _check(inputs):
    snapshots = {key: value.copy() for key, value in inputs.items() if isinstance(value, np.ndarray)}
    with np.errstate(all='raise'):
        expected = _dense(**inputs)
        result = pbd_surface_bind(**inputs)
    for key, snapshot in snapshots.items():
        np.testing.assert_array_equal(inputs[key], snapshot, strict=True)
    np.testing.assert_array_equal(result.no_response, expected[-1], strict=True)
    dtype = inputs['position'].dtype
    for actual, target in zip(result[:-1], expected[:-1], strict=True):
        assert actual.shape == target.shape and actual.dtype == dtype
        ratio = np.abs(actual - target) / (16 * np.finfo(dtype).eps * (1 + np.abs(target)))
        assert ratio.max(initial=0) <= 1
    fixed = inputs['valid'] & (inputs['inv_mass'] == 0)
    assert result.position[fixed].tobytes() == inputs['position'][fixed].tobytes()
    np.testing.assert_array_equal(result.velocity[fixed | ~inputs['valid']], 0)
    np.testing.assert_array_equal(result.position[~inputs['valid']], 0)
    np.testing.assert_array_equal(result.multiplier[result.no_response], 0)
    np.testing.assert_array_equal(result.correction[result.no_response], 0)
    np.testing.assert_array_equal(result.correction[fixed[:, inputs['bindings']]], 0)
    return result


@pytest.mark.parametrize('weights', [(0, 1, 0), (0.25, 0, 0.75), (0.2, 0.3, 0.5)])
@pytest.mark.parametrize('dt,softness,rounds', [(0.5, 0, 1), (0.25, 0.125, 4)])
def test_free_balance(dtype, weights, dt, softness, rounds):
    inputs = _case(dtype)
    inputs.update(timestep=dtype(dt), iterations=rounds)
    inputs['weights'][:] = weights
    inputs['compliance'][:] = softness
    result = _check(inputs)
    momentum = (result.position.astype(float) - result.predicted_position) / inputs['inv_mass'][..., None]
    bound = 16 * np.finfo(dtype).eps * (1 + abs(momentum).sum(axis=1))
    np.testing.assert_array_less(np.abs(momentum.sum(axis=1)), bound)
    if not softness:
        np.testing.assert_array_less(abs(result.position[:, 0] - result.anchor[:, 0]),
                                     16 * np.finfo(dtype).eps * (1 + abs(result.anchor[:, 0])))


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('rounds', [0, 1, 5])
def test_shared_nodes(dtype, nenv, rounds):
    inputs = _case(dtype, nenv, 3)
    inputs['iterations'] = rounds
    inputs['weights'][:, 1:] = [[0.5, 0.5, 0], [0.125, 0.125, 0.75]]
    inputs['weights'][1::2, 0] = [0, 0, 1]
    inputs['compliance'][:] = [0.125, 0, 0.25]
    inputs['constraint_valid'][1::3, 1] = False
    inputs['inv_mass'][2::4, 1] = 0
    inputs['valid'][3::5, 3] = False
    _check(inputs)


@pytest.mark.parametrize('fixed', [[0], [2], [1, 2, 3], [0, 1, 2, 3], [0, 1]])
def test_support(dtype, fixed):
    inputs = _case(dtype)
    inputs['position'][0, fixed, 0] = -0.0
    inputs['inv_mass'][0, fixed] = 0
    inputs['compliance'][:] = 0.5
    if fixed == [0, 1]:
        inputs['weights'][:] = [1, 0, 0]
    result = _check(inputs)
    if result.no_response.all():
        np.testing.assert_array_equal(result.position, result.predicted_position)


def test_masked_padding(dtype):
    inputs = _case(dtype, 3)
    inputs['constraint_valid'][0] = False
    inputs['valid'][1, 2] = False
    inputs['position'][1, 2] = np.nan
    inputs['inv_mass'][1, 2] = np.nan
    inputs['weights'][:2] = np.nan
    inputs['compliance'][:2] = np.inf
    result = _check(inputs)
    np.testing.assert_array_equal(result.anchor[:2], 0)
    np.testing.assert_array_equal(result.position[:2], result.predicted_position[:2])


def test_empty(dtype):
    _check(_case(dtype, count=0))


@pytest.mark.parametrize('bad', [(0, 0, 0), (0.5, 0.5, 0.1), (-0.25, 0.5, 0.75), (np.nan, 0, 1), (0, np.inf, 0)])
def test_invalid_weights(dtype, bad):
    inputs = _case(dtype)
    inputs['weights'][:] = bad
    with pytest.raises(ValueError, match='barycentric'):
        pbd_surface_bind(**inputs)


@pytest.mark.parametrize('key,value', [('iterations', -1), ('iterations', True), ('timestep', 0),
                                       ('timestep', np.inf), ('compliance', -1), ('compliance', np.nan),
                                       ('bindings', [0, 1, 2, 0]), ('bindings', [0, 1, 2, 5])])
def test_bad_input(dtype, key, value):
    inputs = _case(dtype)
    if isinstance(inputs[key], np.ndarray):
        inputs[key][:] = value
    else:
        inputs[key] = value
    with pytest.raises(ValueError):
        pbd_surface_bind(**inputs)


CASES = [
    ('vertex', 1, 1), ('edge', 7, 2), ('interior', 7, 1), ('soft', 1, 4),
    ('shared', 7, 0), ('shared', 7, 1), ('shared', 7, 2), ('shared', 129, 4),
    ('reverse', 7, 3), ('coupled', 7, 3), ('fixed_node', 7, 2), ('fixed_face', 7, 2),
    ('fixed_all', 7, 2), ('zero_weight', 7, 2), ('disabled', 7, 2), ('padding', 7, 2),
    ('mixed', 129, 3), ('empty', 7, 2),
]


def case(scene, nenv, iterations):
    rng = np.random.default_rng(114)
    topology = np.array([[0, 1, 2, 3], [4, 1, 2, 3], [1, 0, 4, 2]], np.int32)
    bindings = topology[:1]
    if scene in ('shared', 'mixed', 'reverse'):
        bindings = topology[:2]
        if scene == 'reverse':
            bindings = bindings[::-1]
    elif scene == 'coupled':
        bindings = topology
    elif scene == 'empty':
        bindings = topology[:0]
    shape = (nenv, 5, 3)
    position, velocity, acceleration = (rng.uniform(-1, 1, shape).astype(np.float32) for _ in range(3))
    mass = rng.uniform(.25, 2, shape[:2]).astype(np.float32)
    valid = np.ones_like(mass, bool)
    enabled = np.ones((nenv, len(bindings)), bool)
    weights = rng.dirichlet([1, 2, 3], size=enabled.shape).astype(np.float32)
    compliance = rng.uniform(.01, .2, enabled.shape).astype(np.float32)
    if scene in ('vertex', 'edge', 'interior'):
        compliance.fill(0)
    if scene in ('vertex', 'zero_weight'):
        weights[:] = [1, 0, 0]
    if scene == 'edge':
        weights[:] = [0, .375, .625]
    if scene == 'fixed_node':
        mass[:, 0] = 0
    if scene == 'fixed_face':
        mass[:, 1:4] = 0
    if scene == 'fixed_all':
        mass.fill(0)
    if scene == 'zero_weight':
        mass[:, :2] = 0
    if scene == 'disabled':
        enabled.fill(False)
        bindings = np.array([[0, 0, 2, 3]], np.int32)
    if scene == 'padding':
        valid[:, 3] = False
    if scene == 'mixed':
        enabled[::3, 0] = False
        valid[1::4, 4] = False
        mass[2::5, 2] = 0
        weights[::2, 1] = [.25, .25, .5]
        compliance[:, 1] = 0
    position[mass == 0, 0] = -0.
    position[~valid] = mass[~valid] = np.nan
    inactive = ~enabled | ~valid[:, bindings].all(axis=-1)
    weights[inactive] = np.nan
    compliance[inactive] = np.inf
    return dict(timestep=np.float32(.35 if scene == 'soft' else .5), position=position, velocity=velocity,
                acceleration=acceleration, inv_mass=mass, weights=weights, compliance=compliance, bindings=bindings,
                valid=valid, constraint_valid=enabled, iterations=iterations)


def check(scene, nenv, iterations):
    from neuron_sim.pbd.boundary.pbd_surface_bind import kernel as device

    inputs = case(scene, nenv, iterations)
    snapshots = {name: array.copy() for name, array in inputs.items() if isinstance(array, np.ndarray)}
    expected = reference(**inputs)
    actual = device.pbd_surface_bind(**inputs)
    for name, array in snapshots.items():
        assert inputs[name].tobytes() == array.tobytes()
    np.testing.assert_array_equal(actual.no_response, expected.no_response, strict=True)
    fixed = ~inputs['valid'] | (inputs['inv_mass'] == 0)
    for field in expected._fields[:-1]:
        got, target = getattr(actual, field), getattr(expected, field)
        assert got.shape == target.shape and got.dtype == target.dtype == np.float32
        if not target.size:
            continue
        if field in ('predicted_position', 'position', 'velocity'):
            exact = fixed
        elif field == 'correction':
            exact = fixed[:, inputs['bindings']] | expected.no_response[..., None]
        else:
            exact = expected.no_response
        assert got[exact].tobytes() == target[exact].tobytes(), field
        ref = target.astype(np.float64)
        ratio = np.abs(got - ref) / ((1 + np.abs(ref)) * (16 * np.finfo(np.float32).eps))
        index = tuple(map(int, np.unravel_index(ratio.argmax(), ratio.shape)))
        assert ratio.max() <= 1, (field, index, got[index], target[index])
    if expected.no_response.all() or not iterations:
        assert actual.position.tobytes() == actual.predicted_position.tobytes()


@pytest.mark.simulator
@pytest.mark.parametrize('scene,nenv,iterations', CASES)
def test_simulated(scene, nenv, iterations):
    check(scene, nenv, iterations)


@pytest.mark.simulator
@pytest.mark.parametrize('field,value', [('weights', [.1, .1, .1]), ('compliance', -1), ('bindings', [0, 1, 2, 1]),
                                         ('bindings', [0, 1, 2, 5]), ('iterations', -1), ('timestep', 0)])
def test_invalid(field, value):
    from neuron_sim.pbd.boundary.pbd_surface_bind import kernel as device

    inputs = case('soft', 1, 2)
    if isinstance(inputs[field], np.ndarray):
        inputs[field][:] = value
    else:
        inputs[field] = value
    with pytest.raises(ValueError):
        device.pbd_surface_bind(**inputs)
