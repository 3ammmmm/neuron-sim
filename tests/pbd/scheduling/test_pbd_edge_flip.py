"""Compare both NKI execution levels against the float32 surface transition."""

from itertools import combinations
from math import dist

import numpy as np
import pytest

from neuron_sim.pbd.scheduling.pbd_dynamic_topology.reference import EdgeHistory
from neuron_sim.pbd.scheduling.pbd_edge_flip.reference import pbd_edge_flip
from tests.pbd.scheduling.test_pbd_dynamic_topology import _compile


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _scene(dtype, batch=1, bent=False):
    rng = np.random.default_rng(88)
    quats = rng.standard_normal((batch, 4))
    quats /= np.linalg.norm(quats, axis=1, keepdims=True)
    surface = np.array([[0., 0., 0.], [1., 0., 0.], [1.25, .75, 0.], [.5, 1.25, 0.], [-.5, .75, 0.]])
    material = np.tile(surface, (batch, 1, 1)).astype(dtype)
    surface[:, :2] *= [1.12, .89]
    if bent:
        surface[:, 2] = [0, .1, -.15, .13, -.08]
    axis = quats[:, None, 1:]
    cross = np.cross(axis, surface)
    position = surface + 2 * (quats[:, None, :1] * cross + np.cross(axis, cross))
    return dict(timestep=.25, position=position.astype(dtype), material=material, compliance=.03125,
                velocity=rng.uniform(-.1, .1, position.shape).astype(dtype),
                acceleration=rng.uniform(-.2, .2, position.shape).astype(dtype),
                inv_mass=np.tile([0, .5, 1, 1.5, .75], (batch, 1)).astype(dtype),
                valid=np.ones((batch, 5), bool), face_valid=np.ones((batch, 3), bool),
                triangles=np.tile([[0, 1, 2], [0, 2, 3], [0, 3, 4]], (batch, 1, 1)),
                requests=np.tile([[2, 0], [0, 3], [0, 2], [1, 3]], (batch, 1, 1)))


def _edges(faces):
    return sorted({pair for face in faces for pair in combinations(sorted(face), 2)})


def _seed(data):
    batch, particles = data['valid'].shape
    pairs = np.array([_edges(faces)[::-1] for faces in data['triangles']])
    ids = pairs[..., 0] * particles + pairs[..., 1]
    values = (ids + np.arange(batch)[:, None] + 1) / 1024
    return EdgeHistory(ids, pairs, values.astype(data['position'].dtype))


def _check_mesh(result, env, expected, particles):
    np.testing.assert_array_equal(result.triangles[env], expected)
    edges = _edges(expected)
    step = result.step
    assert step.count[env] == len(edges)
    np.testing.assert_array_equal(step.history.endpoints[env, :len(edges)], edges)
    np.testing.assert_array_equal(step.history.edge_id[env, :len(edges)],
                                  [left * particles + right for left, right in edges])
    assert np.all(step.history.endpoints[env, len(edges):] == -1)
    assert np.all(step.history.edge_id[env, len(edges):] == -1)
    assert np.all(step.history.multiplier[env, len(edges):] == 0)
    for face, nodes in enumerate(expected):
        for side, pair in enumerate(zip(nodes, np.roll(nodes, -1), strict=True)):
            assert result.face_edges[env, face, side] == edges.index(tuple(sorted(pair)))
            adjacent = [index for index, row in enumerate(expected) if index != face and set(pair) <= set(row)]
            neighbor = -2 if len(adjacent) > 1 else next(iter(adjacent), -1)
            assert result.neighbors[env, face, side] == neighbor
    offsets = step.node_offsets[env]
    assert offsets[0] == 0 and offsets[-1] == 2 * len(edges)
    for node in range(particles):
        actual = step.incident_edges[env, offsets[node]:offsets[node + 1]]
        np.testing.assert_array_equal(actual, [index for index, pair in enumerate(edges) if node in pair])
    return edges


def _close(actual, expected):
    assert actual.dtype in (np.float32, np.float64)
    bound = 16 * np.finfo(actual.dtype).eps * (np.abs(expected) + 1)
    ratio = np.abs(actual.astype(float) - expected) / bound
    assert np.all(ratio <= 1), ratio.max()


def _replay(data, result, env, expected):
    step = result.step
    edges = _check_mesh(result, env, expected, data['valid'].shape[1])
    previous = data['previous']
    old = dict(zip(map(tuple, previous.endpoints[env]), previous.multiplier[env], strict=True))
    initial = np.array([old.get(pair, 0.) for pair in edges], float)
    np.testing.assert_array_equal(step.migrated[env, :len(edges)], initial)
    position, velocity, acceleration, mass, material = (
        data[key][env].astype(float) for key in ('position', 'velocity', 'acceleration', 'inv_mass', 'material'))
    timestep = data['timestep']
    alpha = data['compliance'] / timestep**2
    projected = position.copy()
    moving = mass > 0
    projected[moving] += timestep * (velocity[moving] + timestep * acceleration[moving])
    _close(step.predicted_position[env], projected)
    rest = np.array([dist(material[left], material[right]) for left, right in edges])
    _close(result.rest_length[env, :len(edges)], rest)
    for index, (left, right) in enumerate(edges):
        length = dist(projected[left], projected[right])
        weight = mass[left] + mass[right]
        if not length or not weight:
            continue
        change = (rest[index] - length - alpha * initial[index]) / (weight + alpha)
        initial[index] += change
        for axis in range(3):
            offset = (projected[left, axis] - projected[right, axis]) * change / length
            projected[left, axis] += mass[left] * offset
            projected[right, axis] -= mass[right] * offset
    _close(step.history.multiplier[env, :len(edges)], initial)
    _close(step.position[env], projected)
    _close(step.velocity[env], (projected - position) / timestep)
    assert step.position[env, ~moving].tobytes() == data['position'][env, ~moving].tobytes()
    assert not step.velocity[env, ~moving].any()
    for field in (step.history.multiplier, result.rest_length, step.position, step.predicted_position, step.velocity):
        assert field.dtype == data['position'].dtype


@pytest.mark.parametrize('batch', [1, 7, 129])
@pytest.mark.parametrize('bent', [False, True])
def test_rotated_patch(dtype, batch, bent):
    data = _scene(dtype, batch, bent)
    data['previous'] = _seed(data)
    data['requests'][1::2] = [[3, 0], [0, 2], [0, 3], [2, 4]]
    before = data['triangles'].copy()
    result = pbd_edge_flip(**data)
    np.testing.assert_array_equal(data['triangles'], before)
    for env in range(batch):
        np.testing.assert_array_equal(result.accepted[env], [True, False, False, False])
        expected = ([[0, 1, 2], [2, 4, 0], [4, 2, 3]] if env % 2 else [[1, 3, 0], [3, 1, 2], [0, 3, 4]])
        _replay(data, result, env, expected)


@pytest.mark.parametrize('fixed', [False, True])
def test_consecutive(dtype, fixed):
    data = _scene(dtype, bent=True)
    if fixed:
        data['inv_mass'].fill(0)
    data['previous'] = _seed(data)
    for request, expected in [([0, 2], [[1, 3, 0], [3, 1, 2], [0, 3, 4]]),
                              ([0, 3], [[1, 4, 0], [3, 1, 2], [4, 1, 3]]),
                              ([4, 1], [[0, 3, 4], [3, 1, 2], [3, 0, 1]]),
                              ([1, 3], [[0, 3, 4], [2, 0, 1], [0, 2, 3]])]:
        data['requests'] = np.array([[request]])
        result = pbd_edge_flip(**data)
        assert result.accepted.item()
        _replay(data, result, 0, expected)
        if fixed:
            assert result.step.history.multiplier.tobytes() == result.step.migrated.tobytes()
        data.update(position=result.step.position, velocity=result.step.velocity,
                    triangles=result.triangles, previous=result.step.history)


@pytest.mark.parametrize('bent', [False, True])
@pytest.mark.parametrize('compliance', [0., .125])
def test_quad_enumeration(dtype, bent, compliance):
    data = _scene(dtype, bent=bent)
    for key in ('position', 'material', 'velocity', 'acceleration', 'valid', 'inv_mass'):
        data[key] = data[key][:, :4]
    data['inv_mass'][0, 1] = 0
    data['triangles'] = data['triangles'][:, :2]
    data['face_valid'] = data['face_valid'][:, :2]
    data['previous'] = _seed(data)
    data['compliance'] = compliance
    result = pbd_edge_flip(**data)
    candidates = [triple for triple in combinations(range(4), 3) if {1, 3} <= set(triple)]
    expected = [np.roll(row, -row.index(tip)).tolist() for row, tip in zip(candidates, (1, 3), strict=True)]
    _replay(data, result, 0, expected)
    assert result.step.history.multiplier[0, 0] == result.step.migrated[0, 0]


@pytest.mark.parametrize('case', ['boundary', 'missing', 'nonmanifold', 'duplicate', 'winding', 'same_tip',
                                  'flat_old', 'flat_new', 'concave', 'material', 'disabled', 'padding', 'empty'])
def test_rejected_transaction(dtype, case):
    data = _scene(dtype)
    data['position'][:] = data['material']
    faces = data['triangles'][0]
    data['requests'] = np.array([[[0, 2]]])
    if case == 'boundary':
        data['requests'][0, 0] = [1, 2]
    elif case == 'missing':
        data['requests'][0, 0] = [4, 1]
    elif case == 'nonmanifold':
        faces[2] = [2, 0, 4]
    elif case == 'duplicate':
        faces[2] = [1, 3, 4]
    elif case == 'winding':
        faces[0] = [2, 1, 0]
    elif case == 'same_tip':
        faces[1] = [0, 2, 1]
    elif case == 'flat_old':
        data['position'][0, 1] = [.625, .375, 0]
    elif case == 'flat_new':
        data['position'][0, 2] = [.75, .625, 0]
    elif case in ('concave', 'material'):
        data['position' if case == 'concave' else 'material'][0, 2] = [.5, .5, 0]
    elif case == 'disabled':
        data['face_valid'][0, 0] = False
    elif case == 'padding':
        data['valid'][0, 1] = False
    elif case == 'empty':
        data['requests'] = np.empty((1, 0, 2), int)
    data['previous'] = _seed(data)
    before = faces.copy()
    result = pbd_edge_flip(**data)
    assert not result.accepted.any()
    np.testing.assert_array_equal(result.triangles[0], before)
    assert result.step.position.tobytes() == data['position'].tobytes()
    assert result.step.velocity.tobytes() == data['velocity'].tobytes()
    if case in ('disabled', 'padding'):
        assert np.all(result.face_edges[0, 0] == -1)
        assert result.step.count.item() == 5
    else:
        _check_mesh(result, 0, before, 5)
        np.testing.assert_array_equal(result.step.history.multiplier[0, :result.step.count.item()],
                                      data['previous'].multiplier[0, ::-1])


def test_mixed_batch_and_disjoint_faces(dtype):
    data = _scene(dtype, 2)
    for key in ('position', 'material', 'velocity', 'acceleration', 'valid', 'inv_mass'):
        data[key] = np.concatenate([data[key], data[key]], axis=1)
    data['triangles'] = np.concatenate([data['triangles'], data['triangles'] + 5], axis=1)
    data['face_valid'] = np.ones((2, 6), bool)
    data['requests'] = np.array([[[0, 2], [7, 5]], [[0, 1], [-1, -1]]])
    data['previous'] = _seed(data)
    result = pbd_edge_flip(**data)
    np.testing.assert_array_equal(result.accepted, [[True, True], [False, False]])
    _replay(data, result, 0, [[1, 3, 0], [3, 1, 2], [0, 3, 4], [6, 8, 5], [8, 6, 7], [5, 8, 9]])
    np.testing.assert_array_equal(result.step.position[1], data['position'][1])
    np.testing.assert_array_equal(result.step.velocity[1], data['velocity'][1])


def test_stale_diagonal(dtype):
    data = _scene(dtype)
    previous = _seed(data)
    deleted = previous.edge_id == 2
    previous.edge_id[deleted] = 8
    previous.endpoints[deleted] = [1, 3]
    previous.multiplier[deleted] = 7
    result = pbd_edge_flip(**data, previous=previous)
    diagonal = result.step.history.edge_id == 8
    assert result.step.migrated[diagonal].item() == 0
    assert previous.edge_id[deleted].item() == 8
    assert previous.multiplier[deleted].item() == 7


def test_reversed_surface_and_cyclic_permutation(dtype):
    data = _scene(dtype, bent=True)
    data['triangles'][0] = [[1, 0, 2], [3, 2, 0], [4, 3, 0]]
    data['requests'][0, 0] = [0, 1]
    data['requests'][0, 1] = [0, 2]
    result = pbd_edge_flip(**data)
    np.testing.assert_array_equal(result.accepted[0], [False, True, False, False])
    _check_mesh(result, 0, [[1, 3, 2], [3, 1, 0], [4, 3, 0]], 5)
    assert not result.step.migrated.any()


def test_empty_surface(dtype):
    data = _scene(dtype)
    data['triangles'] = np.empty((1, 0, 3), int)
    data['face_valid'] = np.empty((1, 0), bool)
    result = pbd_edge_flip(**data)
    assert not result.accepted.any()
    assert not result.step.node_offsets.any()
    assert result.step.history.endpoints.shape == (1, 0, 2)
    assert result.step.position.tobytes() == data['position'].tobytes()


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, tmp_path_factory):
    from neuron_sim.pbd.scheduling.pbd_edge_flip import kernel as device

    kernels, replays = {}, {}

    def run(inputs):
        model, data = device.bind(**inputs)
        if model not in kernels:
            kernels[model] = device.build(model)
        kernel = kernels[model]
        batches = []
        for args in kernel.batches(data):
            if request.param == 'nki':
                result = kernel.simulate_batch(*args)
            elif model not in replays:
                result, replays[model] = _compile(kernel, args, tmp_path_factory.mktemp('flip'))
            else:
                result = replays[model](*args)
            for index in (0, 1, 2, 3, 5, 6, 7, 8, 10):
                np.testing.assert_array_equal(result[index], result[index].astype(np.int64))
            assert np.isin(result[1], (0., 1.)).all()
            batches.append(result)
        assert len(batches) == (data.nenv + 127) // 128
        return device.unpack(batches, data)

    return run


def _compare(actual, reference, inputs):
    ratios = {}
    errors = {}
    idle = ~reference.accepted.any(axis=1)
    fixed = idle[:, None] | (inputs['inv_mass'] == 0) | ~inputs['valid']

    def check(result, expected, prefix):
        assert result._fields == expected._fields
        for name in expected._fields:
            path = prefix + name
            value, target = getattr(result, name), getattr(expected, name)
            if isinstance(target, tuple):
                check(value, target, path + '.')
            elif target.dtype.kind != 'f' or name == 'migrated':
                np.testing.assert_array_equal(value, target, err_msg=path)
            else:
                assert value.dtype == target.dtype == np.float32
                assert value.shape == target.shape
                bound = 16 * np.finfo(np.float32).eps * (np.abs(target.astype(float)) + 1)
                error = np.abs(value.astype(float) - target)
                errors[path] = error.max(initial=0.)
                ratio = error / bound
                ratios[path] = ratio.max(initial=0.)
                assert ratios[path] <= 1, (path, ratios[path])
                if name in ('predicted_position', 'position', 'velocity'):
                    np.testing.assert_array_equal(value[fixed].view('u4'), target[fixed].view('u4'))
                if name == 'multiplier':
                    endpoints = reference.step.history.endpoints
                    mass = inputs['inv_mass'][np.arange(len(idle))[:, None, None], endpoints]
                    unchanged = idle[:, None] | (reference.step.history.edge_id < 0) | (mass == 0).all(axis=2)
                    np.testing.assert_array_equal(value[unchanged].view('u4'), target[unchanged].view('u4'))

    check(actual, reference, '')


@pytest.mark.parametrize(('case', 'batch'), [
    ('competition', 1), ('switch', 7), ('stale', 7), ('fixed', 7), ('winding', 7), ('occupied', 7),
    ('material', 7), ('geometry', 7), ('nonmanifold', 7), ('masked', 7), ('mixed', 129), ('reverse', 1),
])
def test_transition(launch, case, batch):
    inputs = _scene(np.float32, batch, bent=case != 'competition')
    previous = _seed(inputs)
    inputs['previous'] = previous
    requests = inputs['requests']
    if case == 'competition':
        requests[:] = [[0, 2], [2, 0], [0, 3], [1, 3]]
    elif case == 'switch':
        requests[::2] = [[3, 0], [0, 2], [3, 0], [-1, -1]]
    elif case == 'stale':
        previous.edge_id[:, 0] = 8
        previous.endpoints[:, 0] = [1, 3]
        previous.multiplier[:, 0] = 10
        previous.endpoints[:, -1] = [1, 0]
    elif case == 'fixed':
        inputs['inv_mass'][::2] = 0
        inputs['inv_mass'][1::2, 3] = 0
    elif case in ('winding', 'occupied', 'nonmanifold'):
        requests[:, 1:] = -1
        if case == 'winding':
            inputs['triangles'][:, 1] = [2, 0, 3]
        else:
            inputs['triangles'][:, 2] = [1, 3, 4] if case == 'occupied' else [0, 2, 4]
    elif case in ('geometry', 'material'):
        table = inputs['position' if case == 'geometry' else 'material']
        table[:, 3] = .8 * table[:, 1] + .2 * table[:, 2] + .1 * (table[:, 1] - table[:, 0])
        requests[:, 1:] = -1
    elif case == 'masked':
        inputs['face_valid'][::2] = False
        inputs['triangles'][::2] = -99
        inputs['valid'][1::2, 2] = False
    elif case == 'mixed':
        requests[1::3] = [[1, 0], [-1, -1], [2, 2], [9, 1]]
        inputs['face_valid'][2::3, 0] = False
        inputs['valid'][::5, 4] = False
    elif case == 'reverse':
        inputs['previous'] = None
        inputs['triangles'][:] = inputs['triangles'][:, ::-1, ::-1].copy()
    expected = pbd_edge_flip(**inputs)
    actual = launch(inputs)
    _compare(actual, expected, inputs)
    if case in ('material', 'geometry', 'occupied', 'winding', 'masked', 'nonmanifold'):
        assert not actual.accepted.any()
    if case == 'competition':
        np.testing.assert_array_equal(actual.accepted, [[True, False, False, False]])
        np.testing.assert_array_equal(actual.triangles[0, :2], [[1, 3, 0], [3, 1, 2]])
    if case == 'stale':
        assert np.all(actual.step.migrated[np.isin(actual.step.history.edge_id, (1, 8))] == 0)
    if case == 'mixed':
        assert actual.accepted[0, 0] and actual.accepted[128, 1] and not actual.accepted[1].any()
    if case == 'reverse':
        inputs.update(triangles=actual.triangles, position=actual.step.position, velocity=actual.step.velocity,
                      previous=EdgeHistory(*actual.step.history))
        requests[:] = [[3, 1], [-1, -1], [0, 2], [1, 3]]
        expected = pbd_edge_flip(**inputs)
        assert expected.accepted[0, 0]
        _compare(launch(inputs), expected, inputs)


def test_diagonal_reservation(launch):
    inputs = _scene(np.float32, 3, bent=True)
    for name in ('position', 'material', 'velocity', 'acceleration', 'inv_mass', 'valid'):
        array = inputs[name]
        inputs[name] = np.concatenate((array[:, :4], array[:, [0, 2, 1, 3]]), axis=1)
    faces = np.tile([[0, 1, 2], [0, 2, 3], [4, 1, 5], [4, 5, 3]], (3, 1, 1))
    faces[1, 2:] = [[4, 6, 5], [4, 5, 7]]
    requests = np.tile([[0, 2], [4, 5]], (3, 1, 1))
    requests[2] = [[5, 4], [2, 0]]
    inputs.update(triangles=faces, face_valid=np.ones((3, 4), bool), requests=requests)
    expected = pbd_edge_flip(**inputs)
    actual = launch(inputs)
    _compare(actual, expected, inputs)
    np.testing.assert_array_equal(actual.accepted, [[True, False], [True, True], [True, False]])
