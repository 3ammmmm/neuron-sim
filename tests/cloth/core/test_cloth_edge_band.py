"""Independent incidence counts and two-end spring checks for cloth trim.

Two-level checks of static boundary identity and per-frame band mechanics.
"""

from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.cloth.core.cloth_edge_band.reference import boundary_loops, cloth_edge_band
from tests.support import compiled

RING = np.array([[0, 2, 3], [0, 3, 1], [2, 4, 5], [2, 5, 3],
                 [4, 6, 7], [4, 7, 5], [6, 0, 1], [6, 1, 7]])
NODES = [[-2, -2, 0], [-1, -1, 0], [2, -2, 0], [1, -1, 0],
         [2, 2, 0], [1, 1, 0], [-2, 2, 0], [-1, 1, 0]]
SQUARE = [[0, 1, 2], [0, 2, 3]]
equal = np.testing.assert_array_equal


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _boundary(faces):
    counts = Counter(tuple(sorted(pair)) for face in faces for pair in combinations(face, 2))
    return np.array(sorted(pair for pair, count in counts.items() if count == 1), dtype=int).reshape(-1, 2)


@pytest.mark.parametrize('reverse', [False, True])
def test_hole(reverse):
    faces = RING[::-1].copy()
    if reverse:
        faces[::2] = faces[::2, ::-1]
    edges, labels = boundary_loops(faces, 8)
    equal(edges, _boundary(RING))
    equal(labels, [0, 0, 1, 1, 0, 1, 0, 1])


def test_disconnected():
    edges, labels = boundary_loops([[3, 5, 4], [2, 1, 0]], 7)
    equal(edges, [[0, 1], [0, 2], [1, 2], [3, 4], [3, 5], [4, 5]])
    equal(labels, [0, 0, 0, 1, 1, 1])


def test_internal_diagonal(dtype):
    reference = np.array([[0, 0, 0], [5, 0, 0], [5, 5, 0], [0, 5, 0]], dtype=dtype)
    position = np.array([[[0, 0, 0], [5, 0, 0], [8, 4, 0], [3, 4, 0]]], dtype=dtype)
    result = cloth_edge_band(reference, position, np.zeros_like(position), SQUARE, 7)
    equal(result.edges, _boundary(SQUARE))
    equal(result.node_force, 0)
    equal(result.energy, 0)


@pytest.mark.parametrize('faces', [np.empty((0, 3), int), [[0, 1, 2], [1, 2, 3], [0, 2, 3], [0, 1, 3]]])
def test_no_boundary(dtype, faces):
    reference = np.array(NODES[:4], dtype=dtype)
    position = reference[None]
    result = cloth_edge_band(reference, position, position, faces, 3, 1, 2, fixed=True)
    assert result.edges.shape == (0, 2)
    assert result.loop_id.shape == (0,)
    assert result.edge_force.shape == (1, 0, 2, 3)
    equal(result.node_force, 0)
    equal(result.reaction, 0)


@pytest.mark.parametrize('length, speed, preload', [(2, 0, 0), (2, 0, 3), (3, 2, 1), (1, -1, 2), (0, 4, 1)])
def test_one_edge(dtype, length, speed, preload):
    reference = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0]], dtype=dtype)
    position = reference[None].copy()
    position[0, 1] = [0, 0, length]
    velocity = np.array([[[1, 2, 3], [8, -6, 3 + speed], [0, 0, 0]]], dtype=dtype)
    result = cloth_edge_band(reference, position, velocity, [[0, 1, 2]], 4, 3, preload,
                             region=[True, False, False], fixed=[True, False, True])
    change = length - 2
    tension = 4 * change + 3 * speed + preload if length else 0
    equal(result.edge_valid, [[length > 0, True, True]])
    equal(result.extension[0, 0], change)
    equal(result.extension_rate[0, 0], speed if length else 0)
    equal(result.tension, [[tension, 0, 0]])
    equal(result.node_force, [[[0, 0, tension], [0, 0, -tension], [0, 0, 0]]])
    equal(result.reaction, [[[0, 0, -tension], [0, 0, 0], [0, 0, 0]]])
    equal(result.energy, [[2 * change**2 + preload * change, 0, 0]])
    equal(result.dissipation, [[3 * speed**2 if length else 0, 0, 0]])


@pytest.mark.parametrize('envs', [1, 7, 129])
def test_springs(dtype, envs):
    rng = np.random.default_rng(2207)
    reference = (NODES + rng.normal(0, 0.1, (8, 3))).astype(dtype)
    position = (reference + rng.normal(0, 0.3, (envs, 8, 3))).astype(dtype)
    velocity = rng.normal(size=position.shape).astype(dtype)
    edges = _boundary(RING)
    shape = (envs, len(edges))
    params = rng.uniform(0, 1, (3, *shape)).astype(dtype)
    region = rng.random(shape) > 0.25
    region[0] = edges[:, 0] % 2 == 1
    fixed = rng.random(position.shape[:2]) > 0.5
    result = cloth_edge_band(reference, position, velocity, RING, *params, region=region, fixed=fixed)
    equal(result.edges, edges)
    equal(result.loop_id, edges[:, 0] % 2)
    equal(result.edge_valid, True)
    equal(result.edge_force[~region], 0)
    equal(result.reaction[~fixed], 0)
    equal(result.reaction[fixed], -result.node_force[fixed])
    equal(result.edge_force[:, :, 0], -result.edge_force[:, :, 1])
    rest = np.empty(len(edges))
    length, extension, rate, tension, energy, loss, scale = np.empty((7, *shape))
    pair = np.zeros((*shape, 2, 3))
    loads = np.zeros(position.shape)
    magnitudes = np.zeros_like(loads)
    for index, (start, end) in enumerate(edges):
        rest[index] = np.linalg.norm(reference[end].astype(float) - reference[start])
        for env in range(envs):
            key = env, index
            delta = position[env, end].astype(float) - position[env, start]
            relative = velocity[env, end].astype(float) - velocity[env, start]
            length[key] = np.linalg.norm(delta)
            change = length[key] - rest[index]
            extension[key] = change
            speed = relative.dot(delta) / length[key]
            rate[key] = speed
            spring, damper, preload = params[:, env, index].astype(float) * region[key]
            tension[key] = spring * change + damper * speed + preload
            scale[key] = abs(spring * change) + abs(damper * speed) + preload
            energy[key] = spring * change**2 / 2 + preload * change
            loss[key] = damper * speed**2
            for side, node in enumerate((start, end)):
                force = (-1)**side * tension[key] / length[key] * delta
                pair[env, index, side] = force
                loads[env, node] += force
                magnitudes[env, node] += abs(force)

    def check(actual, expected, terms=None):
        assert actual.dtype == dtype and actual.shape == expected.shape
        bound = 16 * np.finfo(dtype).eps * (1 + (abs(expected) if terms is None else terms))
        ratio = abs(actual.astype(float) - expected) / bound
        assert np.max(ratio) <= 1
        return np.max(ratio)

    check(result.rest_length, rest)
    check(result.length, length)
    check(result.extension, extension, length + rest)
    check(result.extension_rate, rate)
    check(result.tension, tension, scale)
    check(result.edge_force, pair)
    check(result.node_force, loads, magnitudes)
    check(result.reaction, np.where(fixed[..., None], -loads, 0), magnitudes)
    check(result.energy, energy)
    check(result.dissipation, loss)


@pytest.mark.parametrize('faces, message', [
    ([[0, 1, 2], [1, 0, 3], [4, 0, 1]], 'non-manifold edge'),
    ([[0, 1, 2], [0, 3, 4]], 'non-manifold boundary vertex'),
    ([[0, 1, 2], [1, 0, 2]], 'repeated'), ([[2, 1, 2]], 'repeated'),
])
def test_bad_mesh(faces, message):
    with pytest.raises(ValueError, match=message):
        boundary_loops(faces, 5)


@pytest.mark.parametrize('index', [-1, 3])
def test_bad_index(index):
    with pytest.raises(IndexError):
        boundary_loops([[0, 1, index]], 3)


def test_zero_rest(dtype):
    reference = np.array(NODES, dtype=dtype)
    reference[2] = reference[0]
    with pytest.raises(ValueError, match='rest lengths'):
        cloth_edge_band(reference, reference[None], reference[None], RING, 1)


EQUAL = np.testing.assert_array_equal
LIMIT = 16 * np.finfo(np.float32).eps


def _check(result, expected, stiffness, damping, pretension, region, fixed):
    EQUAL(result.edges, expected.edges)
    region = np.broadcast_to(region, expected.length.shape)
    fixed = np.broadcast_to(fixed, expected.node_force.shape[:2])
    spring, damper, preload = (np.where(region, field, 0).astype(float)
                               for field in (stiffness, damping, pretension))
    terms = abs(spring * expected.extension) + abs(damper * expected.extension_rate) + preload
    loads = np.zeros_like(expected.node_force, dtype=float)
    np.add.at(loads, (slice(None), expected.edges), abs(expected.edge_force))
    scales = {'tension': terms, 'node_force': loads, 'reaction': loads * fixed[..., None]}
    ratios = {}
    for name, got, want in zip(expected._fields, result, expected, strict=True):
        assert got.shape == want.shape and got.dtype == want.dtype, name
        if want.dtype != np.float32:
            EQUAL(got, want, err_msg=name)
            continue
        assert np.isfinite(got).all(), name
        bound = LIMIT * (1 + scales.get(name, abs(want.astype(float))))
        ratios[name] = np.max(abs(got.astype(float) - want) / bound, initial=0.)
        assert ratios[name] <= 1, (name, ratios[name])
    EQUAL(result.edge_force[:, :, 0], -result.edge_force[:, :, 1])
    EQUAL(result.edge_force[~region | ~expected.edge_valid], 0)
    EQUAL(result.tension[~region | ~expected.edge_valid], 0)
    EQUAL(result.energy[~region], 0)
    EQUAL(result.dissipation[~region], 0)
    EQUAL(result.reaction[~fixed], 0)
    EQUAL(result.reaction[fixed], -result.node_force[fixed])


def _mesh(case):
    if case in ('diagonal', 'corner', 'fixed', 'compression', 'preload', 'damping', 'collapsed'):
        return np.array([[0, 0, 0], [5, 0, 0], [5, 5, 0], [0, 5, 0]], np.float32), SQUARE
    if case == 'closed':
        return np.array(NODES[:4], np.float32), [[0, 1, 2], [1, 2, 3], [0, 2, 3], [0, 1, 3]]
    if case == 'separate':
        return np.array(NODES, np.float32), [[3, 5, 4], [2, 1, 0]]
    faces = RING.copy()
    if case == 'rewound':
        faces[::2] = faces[::2, ::-1]
        faces = faces[::-1]
    return np.array(NODES, np.float32), faces


def _frames(case, reference, faces, nenv):
    edges, loops = boundary_loops(faces, len(reference))
    rng = np.random.default_rng(122 + nenv)
    shape = (nenv, len(reference), 3)
    position = (reference + rng.normal(0, .25, shape)).astype(np.float32)
    velocity = rng.normal(size=shape).astype(np.float32)
    stiffness, damping, preload = rng.random((3, nenv, len(edges)), dtype=np.float32)
    region = rng.random(stiffness.shape) > .2
    fixed = rng.random(shape[:2]) > .4
    if case == 'diagonal':
        position[:] = [[0, 0, 0], [5, 0, 0], [8, 4, 0], [3, 4, 0]]
        yield position, velocity, 7, 0, 0, True, True
        return
    if case == 'corner':
        yield np.broadcast_to(reference, shape), velocity, 0, 0, [2, 3, 0, 0], True, [True, False, False, False]
        return
    if case == 'fixed':
        fixed[:] = True
    elif case == 'compression':
        yield np.broadcast_to(reference * .5, shape), velocity, 2, 0, 0, True, fixed
        return
    elif case == 'preload':
        stiffness.fill(0)
        damping.fill(0)
    elif case == 'damping':
        stiffness.fill(0)
        preload.fill(0)
    elif case == 'collapsed':
        position[-1, 1] = position[-1, 0]
        region[-1, 0] = True
    elif case == 'hole':
        region[:] = loops == 1
    elif case == 'inactive':
        region.fill(False)
        stiffness.fill(np.nan)
        damping.fill(np.inf)
        preload.fill(-1)
    yield position, velocity, stiffness, damping, preload, region, fixed
    if case == 'toggle':
        yield position * .75, -velocity, damping, preload, stiffness, ~region, ~fixed


def _compiled(program, data, folder):
    L2 = compiled.namespace()
    for index, args in enumerate(program.batches(data)):
        path = folder / str(index)
        path.mkdir(parents=True)
        neff, outputs = L2['compile_trn2'](program.function, *args, artifacts_dir=str(path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        yield outputs


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('compiler', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,nenv,group', [
    ('diagonal', 1, 1), ('corner', 1, 1), ('fixed', 7, 1), ('compression', 7, 1),
    ('preload', 7, 1), ('damping', 7, 1), ('collapsed', 33, 1), ('hole', 7, 1),
    ('rewound', 7, 1), ('separate', 7, 1), ('inactive', 7, 1), ('toggle', 7, 1),
    ('closed', 1, 1), ('mixed', 1, 1), ('tail', 129, 1), ('packed', 129, 2),
])
def test_band(level, case, nenv, group, tmp_path):
    from neuron_sim.cloth.core.cloth_edge_band import kernel as band
    from tests.support.kernel_contract_checks import simulator_only

    reference, faces = _mesh(case)
    program = band.build(reference, faces, G=group)
    for frame, args in enumerate(_frames(case, reference, faces, nenv)):
        position, velocity, *params = args
        expected = cloth_edge_band(reference, position, velocity, faces, *params)
        if level == 'nki':
            with simulator_only():
                result = program.run(*args)
        else:
            data = program.prepare(*args)
            result = program.unpack(_compiled(program, data, tmp_path / str(frame)), nenv)
        _check(result, expected, *params)
        if case == 'diagonal':
            EQUAL(result.edges, [[0, 1], [0, 3], [1, 2], [2, 3]])
            EQUAL(result.node_force, 0)
            EQUAL(result.energy, 0)
        elif case == 'corner':
            EQUAL(result.node_force[0, 0], [2, 3, 0])
            EQUAL(result.reaction[0, 0], [-2, -3, 0])
        elif case == 'collapsed':
            assert not result.edge_valid[-1, 0]
            assert result.extension[-1, 0] == -5
            assert result.extension_rate[-1, 0] == 0
        elif case == 'compression':
            EQUAL(result.tension, -5)
        elif case == 'hole':
            EQUAL(result.loop_id, [0, 0, 1, 1, 0, 1, 0, 1])
            EQUAL(result.node_force[:, ::2], 0)


@pytest.mark.simulator
@pytest.mark.parametrize('faces', [[[0, 1, 2], [1, 0, 3], [0, 1, 4]], [[0, 1, 2], [0, 3, 4]],
                                   [[0, 1, 2], [2, 1, 0]], [[0, 0, 1]]])
def test_nonmanifold(faces):
    from neuron_sim.cloth.core.cloth_edge_band import kernel as band

    with pytest.raises(ValueError):
        band.build(np.array(NODES, np.float32), faces)


@pytest.mark.simulator
def test_public_entry():
    from neuron_sim.cloth.core.cloth_edge_band import kernel as band
    from tests.support.kernel_contract_checks import simulator_only

    reference, faces = _mesh('separate')
    position = reference[None]
    with simulator_only():
        result = band.cloth_edge_band(reference, position, position, faces, 1.)
    _check(result, cloth_edge_band(reference, position, position, faces, 1.), 1., 0., 0., True, False)
    with pytest.raises(ValueError, match='rest lengths'):
        band.build(np.zeros_like(reference), faces)
