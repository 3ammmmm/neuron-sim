"""Independent quaternion eigenvector differential and dense joint replay, then runtime cluster fits, coupled
multipliers and particle commits on both NKI levels.
"""

from collections import Counter
from dataclasses import replace
from itertools import count
from json import loads
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.pbd.shape.pbd_cluster_joint.reference import _linearize, pbd_cluster_joint
from neuron_sim.pbd.shape.pbd_cluster_joint.reference import pbd_cluster_joint as reference
from tests.support import compiled


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _reference_case(dtype, count=1, shared=False, rounds=1):
    rng = np.random.default_rng(26)
    points = np.array([[-1, -1, 1], [-1, 1, -1], [1, -1, -1], [1, 1, 1]]) * 0.375
    rest = np.tile(np.vstack((points, points + [0.75, 0, 0])), (count, 1, 1)).astype(dtype)
    membership = np.array([[True] * 4 + [False] * 4, [False] * 4 + [True] * 4])
    membership[1, 3] = shared
    position = (rest + rng.normal(0, 0.06, rest.shape)).astype(dtype)
    return dict(timestep=0.25, position=position, velocity=rng.normal(0, 0.08, rest.shape).astype(dtype),
                acceleration=rng.normal(0, 0.1, rest.shape).astype(dtype), rest_position=rest,
                mass=rng.uniform(0.7, 1.7, rest.shape[:2]).astype(dtype), membership=membership,
                fixed=np.zeros(rest.shape[:2], bool), valid=np.ones(rest.shape[:2], bool),
                local_anchor=np.tile([[0.3, 0.1, -0.15], [-0.28, 0.15, 0.02]], (count, 1, 1)).astype(dtype),
                reference_direction=np.tile([[1, 2, 0], [0, 3, 1]], (count, 1, 1)).astype(dtype),
                compliance=rng.uniform(0.03, 0.1, (count, 2)).astype(dtype), iterations=rounds)


def _reference_check(actual, expected, scale=None, rounds=1):
    expected = np.asarray(expected, np.float64)
    assert actual.shape == expected.shape and np.isfinite(actual).all()
    bound = 16 * np.finfo(actual.dtype).eps * max(1, rounds) * (1 + (abs(expected) if scale is None else scale))
    ratio = abs(actual.astype(np.float64) - expected) / bound
    assert ratio.max() <= 1, (ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))


def _rotate(quat):
    scalar, vector = quat[0], quat[1:]
    return ((scalar**2 - vector @ vector) * np.eye(3) + 2 * np.outer(vector, vector)
            + 2 * scalar * np.cross(vector, np.eye(3)).T)


_BASIS = np.eye(4)
_FORM = np.array([[(_rotate(first + second) - _rotate(first - second)) / 4
                   for second in _BASIS] for first in _BASIS])


def _reference_fit(data, env, current):
    """Polarize the quaternion objective; perturb its dominant eigenvector."""
    jacobian = np.zeros((6, current.size))
    anchors, directions = [], []
    for side, members in enumerate(data['membership']):
        indices = np.flatnonzero(members & data['valid'][env])
        masses = data['mass'][env, indices].astype(float)
        rest = data['rest_position'][env, indices].astype(float)
        local = rest - np.average(rest, axis=0, weights=masses)
        derivative = np.einsum('p,pj,abij->piab', masses, local, _FORM)
        center = np.average(current[indices], axis=0, weights=masses)
        objective = np.einsum('pi,piab->ab', current[indices] - center, derivative)
        values, basis = np.linalg.eigh(objective)
        quat = basis[:, -1] / np.linalg.norm(basis[:, -1])
        other = basis[:, :-1]
        sensitivity = (other / (values[-1] - values[:-1])) @ other.T
        dquat = np.einsum('ab,pibc,c->pia', sensitivity, derivative, quat)
        rotation = _rotate(quat)
        offset = data['local_anchor'][env, side].astype(float)
        axis = data['reference_direction'][env, side].astype(float)
        axis /= np.linalg.norm(axis)
        anchors.append(center + rotation @ offset)
        directions.append(rotation @ axis)
        differential = 2 * np.einsum('a,abij,pnb->pnij', quat, _FORM, dquat)
        delta = differential @ offset + (masses / masses.sum())[:, None, None] * np.eye(3)
        blocks = np.concatenate((delta, differential @ axis), axis=-1)
        columns = (3 * indices[:, None] + np.arange(3)).ravel()
        jacobian[:, columns] += (-1)**side * blocks.reshape(-1, 6).T
    error = np.r_[anchors[0] - anchors[1], directions[0] - directions[1]]
    return np.array(anchors), np.array(directions), error, jacobian


def _replay(data):
    result = pbd_cluster_joint(**data)
    dt = data['timestep']
    rounds = data['iterations']
    for field in result[:-1]:
        assert field.dtype == data['position'].dtype
    assert result.no_response.dtype == np.bool_
    for env, original in enumerate(data['position'].astype(float)):
        mobile = data['valid'][env] & ~data['fixed'][env]
        predicted = np.where(data['valid'][env, :, None], original, 0)
        predicted[mobile] += dt * (data['velocity'][env, mobile].astype(float)
                                   + dt * data['acceleration'][env, mobile].astype(float))
        current = predicted.copy()
        mobility = np.zeros(len(original))
        mobility[mobile] = 1 / data['mass'][env, mobile].astype(float)
        inverse = np.diag(mobility.repeat(3))
        regularizer = np.diag(data['compliance'][env].astype(float).repeat(3)) / dt**2
        multiplier = np.zeros(6)
        for step in range(rounds + 1):
            anchors, axes, error, jacobian = _reference_fit(data, env, current)
            response = jacobian @ inverse @ jacobian.T
            if step == rounds or not response.any():
                break
            change = np.linalg.solve(response + regularizer, -error - regularizer @ multiplier)
            multiplier += change
            current += (inverse @ jacobian.T @ change).reshape(current.shape)
        assert result.no_response[env] == (not response.any())
        _reference_check(result.predicted_position[env], predicted)
        _reference_check(result.position[env], current)
        _reference_check(result.anchor[env], anchors)
        _reference_check(result.direction[env], axes)
        _reference_check(result.constraint[env], error, np.vstack((abs(anchors).sum(0), abs(axes).sum(0))).ravel())
        _reference_check(result.multiplier[env], multiplier)
        velocity = np.zeros_like(original)
        velocity[mobile] = (current[mobile] - original[mobile]) / dt
        scale = np.zeros_like(original)
        scale[mobile] = (abs(current[mobile]) + abs(original[mobile])) / dt
        _reference_check(result.velocity[env], velocity, scale, rounds)
        assert result.position[env, ~mobile].tobytes() == predicted[~mobile].astype(result.position.dtype).tobytes()
        assert not result.velocity[env, ~mobile].any()
    return result


@pytest.mark.parametrize('shared', [False, True])
@pytest.mark.parametrize('count,rounds', [(1, 0), (1, 1), (7, 4), (129, 3)])
def test_dense_replay(dtype, shared, count, rounds):
    data = _reference_case(dtype, count, shared, rounds)
    data['fixed'][1::3, 2] = True
    _replay(data)


@pytest.mark.parametrize('shared', [False, True])
def test_node_gradient(dtype, shared):
    data = _reference_case(dtype, shared=shared)
    weights = data['membership'][None] * data['mass'][:, None]
    weights /= weights.sum(-1, keepdims=True)
    rest = data['rest_position']
    offsets = rest[:, None] - (weights @ rest)[:, :, None]
    axis = data['reference_direction']
    unit = axis / np.linalg.norm(axis, axis=-1, keepdims=True)
    actual = _linearize(data['position'], weights, offsets, data['local_anchor'], unit)
    expected = _reference_fit(data, 0, data['position'][0].astype(float))
    _reference_check(actual[3].reshape(6, -1), expected[3])


@pytest.mark.parametrize('fixed', [[0, 1, 2, 3], [4, 5, 6, 7], [1, 3, 7], list(range(8))])
def test_support(dtype, fixed):
    data = _reference_case(dtype, rounds=3)
    data['fixed'][:, fixed] = True
    data['position'][:, fixed, 0] = -0.0
    result = _replay(data)
    if len(fixed) == 8:
        assert result.no_response.all() and not result.multiplier.any()


def test_planar_padding(dtype):
    data = _reference_case(dtype, rounds=2)
    data['valid'][:, [2, 6]] = False
    for key in ('mass', 'position', 'rest_position', 'velocity', 'acceleration'):
        data[key][:, [2, 6]] = np.nan
    _replay(data)


@pytest.mark.parametrize('kind', ['empty', 'line', 'collapsed', 'identical'])
def test_no_response(dtype, kind):
    data = _reference_case(dtype, rounds=3)
    if kind == 'empty':
        data['membership'][0] = False
    elif kind == 'line':
        data['rest_position'][:, 4:, 1:] = 0
    elif kind == 'collapsed':
        for key in ('position', 'velocity', 'acceleration'):
            data[key][:, :4] = 0
    else:
        for key in ('membership', 'local_anchor', 'reference_direction'):
            data[key][..., 1, :] = data[key][..., 0, :]
    result = pbd_cluster_joint(**data)
    assert result.no_response.all() and not result.multiplier.any()
    assert result.position.tobytes() == result.predicted_position.tobytes()
    np.testing.assert_array_equal(result.velocity, (result.position - data['position']) / data['timestep'])
    assert not result.constraint.any()
    assert all(np.isfinite(field).all() for field in result)


def test_hard_translation(dtype):
    data = _reference_case(dtype)
    for key in ('velocity', 'acceleration', 'compliance', 'local_anchor'):
        data[key].fill(0)
    data['position'] = data['rest_position'].copy()
    data['mass'][:, :4] = 1
    data['mass'][:, 4:] = 2
    data['reference_direction'][:] = [1, 0, 0]
    result = pbd_cluster_joint(**data)
    expected = data['position'].copy()
    expected[:, :4, 0] += 0.5
    expected[:, 4:, 0] -= 0.25
    _reference_check(result.position, expected)
    _reference_check(result.multiplier, [[2, 0, 0, 0, 0, 0]])
    _reference_check(result.constraint, np.zeros((1, 6)))


def test_hard_direction(dtype):
    data = _reference_case(dtype)
    for key in ('velocity', 'acceleration', 'local_anchor'):
        data[key].fill(0)
    data['mass'].fill(1)
    data['compliance'][:] = [0.125, 0]
    data['reference_direction'][:] = [[1, 0, 0], [0, 1, 0]]
    points = data['rest_position'][0, :4]
    data['position'][:] = np.tile(points, (2, 1))
    result = pbd_cluster_joint(**data)
    turn = np.cross([0, 0, 1], points)
    _reference_check(result.position[0], np.vstack((points + turn, points - turn)))
    _reference_check(result.multiplier, [[0, 0, 0, -1.125, 1.125, 0]])
    _reference_check(result.constraint, np.zeros((1, 6)))


def test_rigid_equilibrium(dtype):
    data = _reference_case(dtype, rounds=4)
    data['mass'].fill(1)
    data['velocity'].fill(0)
    data['acceleration'].fill(0)
    data['local_anchor'][:] = [[0.375, 0.125, 0], [-0.375, 0.125, 0]]
    data['reference_direction'][:] = [1, 0, 0]
    rotation = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=dtype)
    data['position'] = data['rest_position'] @ rotation.T + dtype(0.5)
    result = pbd_cluster_joint(**data)
    _reference_check(result.anchor, [[[0.5, 0.875, 0.625]] * 2])
    _reference_check(result.direction, [[[0, 1, 0]] * 2])
    _reference_check(result.position, data['position'])
    _reference_check(result.velocity, np.zeros_like(data['velocity']))
    _reference_check(result.multiplier, np.zeros((1, 6)))


def test_rigid_motion(dtype):
    data = _reference_case(dtype, shared=True, rounds=3)
    initial = pbd_cluster_joint(**data)
    rotation = np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]], dtype=dtype)
    shift = np.array([0.25, 0.125, -0.5], dtype=dtype)
    for key in ('position', 'velocity', 'acceleration'):
        data[key] = data[key] @ rotation.T
    data['position'] += shift
    moved = _replay(data)
    for key in ('position', 'predicted_position', 'anchor'):
        _reference_check(getattr(moved, key), getattr(initial, key) @ rotation.T + shift)
    _reference_check(moved.direction, initial.direction @ rotation.T)
    _reference_check(moved.velocity, initial.velocity @ rotation.T,
                     (abs(initial.position @ rotation.T + shift) + abs(data['position'])) / data['timestep'], 3)


@pytest.mark.parametrize('key,value', [('timestep', 0), ('iterations', -1), ('iterations', True),
                                       ('mass', 0), ('compliance', -1), ('reference_direction', 0)])
def test_invalid_input(key, value):
    data = _reference_case(np.float64)
    if isinstance(data[key], np.ndarray):
        data[key].fill(value)
    else:
        data[key] = value
    with pytest.raises(ValueError):
        pbd_cluster_joint(**data)


def _kernel_case(kind, nenv, iterations):
    rng = np.random.default_rng(126 + nenv)
    tetra = np.array([[-1, -1, 1], [1, -1, -1], [-1, 1, -1], [1, 1, 1]], 'f') * .375
    rest = np.tile(np.vstack((tetra, tetra + np.array([.75, 0, 0], 'f'))), (nenv, 1, 1))
    position = rest + rng.normal(0, .045, rest.shape).astype('f')
    membership = np.repeat(np.eye(2, dtype=bool), 4, axis=1)
    mass = rng.uniform(.7, 1.5, (nenv, 8)).astype('f')
    velocity = rng.normal(0, .1, rest.shape).astype('f')
    acceleration = rng.normal(0, .2, rest.shape).astype('f')
    fixed, valid = np.zeros_like(mass, bool), np.ones_like(mass, bool)
    anchor = np.tile(np.array([[.32, -.1, .04], [-.26, .07, -.1]], 'f'), (nenv, 1, 1))
    direction = np.tile(np.array([[1, 2, 0], [0, 3, 1]], 'f'), (nenv, 1, 1))
    compliance = rng.uniform(.04, .12, (nenv, 2)).astype('f')
    if kind == 'shared':
        membership[1, 3] = True
        fixed[:, 0] = True
    elif kind == 'fixed':
        fixed[:, :4] = True
        fixed[0] = True
    elif kind == 'rotated':
        position[:, :4] = tetra[:, [1, 0, 2]] * [-1, 1, 1]
        position[:, 4:] = tetra[:, [0, 2, 1]] * [1, 1, -1] + [.75, 0, 0]
        mass.fill(1)
        velocity.fill(0)
        acceleration.fill(0)
    elif kind == 'hard':
        for field in (anchor, compliance, velocity, acceleration):
            field.fill(0)
        position[:] = rest
        direction[:] = [1, 0, 0]
        mass[:, :4], mass[:, 4:] = 1, 2
        direction[1:, 1] = [0, 1, 0]
        compliance[1:, 0] = .125
        anchor[2:, 0, 1] = .125
        anchor[3:, 1, 0] = -.25
    elif kind == 'planar':
        valid[:, [0, 6]] = False
        for field in (position, velocity, acceleration, rest, mass):
            field[~valid] = np.nan
    elif kind == 'mixed':
        rest[1, :4, 1:] = 0
        valid[2, 4:] = False
        valid[3, :2] = False
        fixed[4] = True
        for field in (position, velocity, acceleration):
            field[5, 4:] = 0
            field[~valid] = np.nan
        for field in (position, velocity, acceleration, rest, mass, compliance):
            field[127] = field[0]
    return dict(timestep=.25, position=position, velocity=velocity, acceleration=acceleration, mass=mass,
                rest_position=rest, membership=membership, fixed=fixed, valid=valid, local_anchor=anchor,
                reference_direction=direction, compliance=compliance, iterations=iterations)


def _kernel_check(actual, expected, data):
    np.testing.assert_array_equal(actual.no_response, expected.no_response, strict=True)
    fixed = data['fixed'] & data['valid']
    inactive = expected.no_response
    for field in (actual.predicted_position, actual.position):
        assert field[fixed].tobytes() == data['position'][fixed].tobytes()
    assert actual.position[inactive].tobytes() == actual.predicted_position[inactive].tobytes()
    for field in ('predicted_position', 'position', 'velocity', 'multiplier'):
        assert getattr(actual, field)[inactive].tobytes() == getattr(expected, field)[inactive].tobytes()
    assert not actual.velocity[fixed].any()
    for field in (actual.predicted_position, actual.position, actual.velocity):
        assert not field[~data['valid']].any()
    ratios = {}
    for name in expected._fields[:-1]:
        got, target = getattr(actual, name), getattr(expected, name)
        assert got.shape == target.shape and got.dtype == target.dtype == np.float32
        assert np.isfinite(got).all() and np.isfinite(target).all()
        scale = abs(target.astype(float))
        rounds = 1
        if name == 'constraint':
            scale = np.concatenate([abs(value.astype(float)).sum(axis=1)
                                    for value in (expected.anchor, expected.direction)], axis=1)
        elif name == 'velocity':
            start = np.where(data['valid'][..., None], data['position'], 0.)
            scale = (abs(start.astype(float)) + abs(expected.position.astype(float))) / data['timestep']
            rounds = max(1, data['iterations'])
        bound = 16 * np.finfo('f').eps * rounds * (scale + 1)
        ratio = abs(got.astype(float) - target) / bound
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        ratios[name] = float(ratio[worst])
        assert ratios[name] <= 1, (name, worst, got[worst], target[worst], bound[worst], ratios[name])


def _compiled(data, tmp_path):
    from neuron_sim.pbd.shape.pbd_cluster_joint import kernel as joint

    model, inputs = joint.bind(**data)
    kernel = joint.build(model)
    assert 0 < kernel.sbuf_peak <= joint.conv.CAPACITY
    compiler = compiled.namespace()['compile_trn2']
    compile_neff = compiler.__globals__['_compile_bir_to_neff']
    batches = count()

    def observe(graph, options, tensors):
        flags = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
        return compile_neff(graph, replace(options, neuronx_cc_args=flags), tensors)

    def launch(*args):
        folder = tmp_path / str(next(batches))
        folder.mkdir()
        with patch.dict(compiler.__globals__, _compile_bir_to_neff=observe):
            neff, outputs = compiler(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        dump, = (folder / 'sg00').glob('bir_debug.*after-coloring_allocator_sb*.json')
        function, = loads(dump.read_text())['functions']
        engines = Counter(ins['engine'] for block in function['blocks'] for ins in block['instructions'])
        intervals = sorted((location['addr'], location['addr'] + location['dims'][1])
                           for allocation in function['allocations']
                           for location in allocation.get('memorylocations', ())
                           if location['type'] == 'SB' and not location.get('runtime_reserved'))
        used = end = 0
        for start, stop in intervals:
            used += max(0, stop - max(start, end))
            end = max(end, stop)
        assert 0 < used <= joint.conv.CAPACITY
        assert engines['DMA'] == kernel.instructions['DMA']
        return outputs

    return joint.run(kernel, inputs, launch)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('kind,nenv,iterations', [('rotated', 1, 0), ('shared', 7, 3), ('hard', 7, 1),
                                                 ('fixed', 7, 1), ('planar', 7, 1), ('mixed', 129, 1)])
def test_projection(level, kind, nenv, iterations, tmp_path):
    from neuron_sim.pbd.shape.pbd_cluster_joint import kernel as joint
    from tests.support import kernel_contract_checks as _testing

    data = _kernel_case(kind, nenv, iterations)
    expected = reference(**data)
    for value in data.values():
        if isinstance(value, np.ndarray):
            value.setflags(write=False)
    if level == 'nki':
        with _testing.simulator_only():
            actual = joint.pbd_cluster_joint(**data)
    else:
        actual = _compiled(data, tmp_path)
    _kernel_check(actual, expected, data)
    if kind == 'mixed':
        np.testing.assert_array_equal(np.flatnonzero(actual.no_response), [1, 2, 3, 4, 5])
        for field in actual:
            assert field[0].tobytes() == field[127].tobytes()
        assert not np.array_equal(actual.multiplier[0], actual.multiplier[128])
    elif kind == 'hard':
        np.testing.assert_array_equal(actual.multiplier[0], [2, 0, 0, 0, 0, 0])
    elif kind == 'shared':
        assert np.all(np.linalg.norm(actual.position[:, 3] - actual.predicted_position[:, 3], axis=1) > 0)


@pytest.mark.simulator
def test_nki_missing_node_reduction(monkeypatch):
    from neuron_sim.pbd.shape.pbd_cluster_joint import kernel as joint

    data = _kernel_case('shared', 7, 1)
    expected = reference(**data)
    gram_entry = joint._gram_entry

    def omit_last(cx, weighted, gradient):
        length = weighted.shape[0] - 1
        return gram_entry(cx, weighted.rows(0, length), gradient.rows(0, length))

    monkeypatch.setattr(joint, '_gram_entry', omit_last)
    broken = joint.pbd_cluster_joint(**data)
    with pytest.raises(AssertionError):
        _kernel_check(broken, expected, data)
