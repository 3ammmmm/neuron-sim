"""Analytic paths, coupled multiplier solutions and boundary power checks, and full-step comparisons on NKI
and compiler-side trn2 simulation.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.pbd.boundary.pbd_material_anchor_path.reference import pbd_material_anchor_path
from neuron_sim.pbd.boundary.pbd_material_anchor_path.reference import pbd_material_anchor_path as reference


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _case(dtype, envs=1, count=1):
    shape = (envs, count)
    position = np.tile(np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0], [2, 2, 0]], dtype), (envs, 1, 1))
    ends = np.array([[1, 0, 0], [0, .5, .5]], dtype)
    return dict(timestep=.5, position=position, velocity=np.zeros_like(position), acceleration=np.zeros_like(position),
                inv_mass=np.ones((envs, 4), dtype), triangles=np.array([[0, 1, 2], [3, 2, 1]]),
                faces=np.tile([0, 1], (count, 1)), key_time=np.tile(np.array([0, 1, 2], dtype), (*shape, 1)),
                key_weights=np.tile(np.stack([ends, ends[::-1]]), (*shape, 1, 1, 1)),
                time=np.full(shape, .5, dtype), rate=np.ones(shape, dtype), target=np.zeros((*shape, 3), dtype),
                target_velocity=np.zeros((*shape, 3), dtype), compliance=np.full(shape, .125, dtype),
                valid=np.ones((envs, 4), bool), constraint_valid=np.ones(shape, bool), iterations=1)


def _reference_check(actual, expected):
    expected = np.asarray(expected, np.float64)
    assert actual.shape == expected.shape
    ratio = np.abs(actual.astype(float) - expected) / (16 * np.finfo(actual.dtype).eps * (1 + np.abs(expected)))
    assert np.all(ratio <= 1), ratio.max()


@pytest.mark.parametrize('time,rate,face,speed', [(-1, 1, 0, 0), (0, -1, 0, 0), (0, 2, 0, 2),
                                                (.375, 1, 0, 1), (1, 1, 1, 1), (1, -2, 0, -2),
                                                (1.25, 0, 1, 0), (2, -1, 1, -1), (2, 1, 1, 0), (3, -1, 1, 0)])
def test_planar_path(dtype, time, rate, face, speed):
    case = _case(dtype)
    case['time'][:] = time
    case['rate'][:] = rate
    case['iterations'] = 0
    result = pbd_material_anchor_path(**case)
    distance = np.clip(time, 0, 2)
    local = distance if face == 0 else 2 - distance
    assert result.face.tolist() == [[face]]
    _reference_check(result.weights, [[[1 - local, local / 2, local / 2]]])
    _reference_check(result.anchor, [[[distance, distance, 0]]])
    _reference_check(result.anchor_velocity, [[[speed, speed, 0]]])
    np.testing.assert_array_equal(result.position, case['position'])
    assert not result.work.any() and not result.node_force.any()


@pytest.mark.parametrize('envs', [1, 7, 129])
def test_deforming_handoff(dtype, envs):
    case = _case(dtype, envs)
    case['iterations'] = 0
    index = np.arange(envs)
    height = (index + 1) / 64
    case['position'][:, 3, 2] = height
    case['velocity'][:, 1, 2] = 1
    case['acceleration'][:, 2, 2] = 4
    case['key_time'][:] = [0, 1, 3]
    case['time'][:, 0] = np.choose(index % 3, [2, 1, 1])
    case['rate'][:, 0] = np.where(index % 3 == 2, -1, 2)
    result = pbd_material_anchor_path(**case)
    outgoing = index % 3 != 2
    interior = index % 3 == 0
    np.testing.assert_array_equal(result.face[:, 0], outgoing.astype(int))
    planar = np.where(interior, 1.5, 1)
    depth = np.where(interior, .375 + height / 2, .75)
    tangent = np.where(outgoing, 1, -1)
    vertical = np.where(interior, .75, 1.5) + np.where(outgoing, height - .75, -.75)
    _reference_check(result.anchor[:, 0], np.column_stack([planar, planar, depth]))
    _reference_check(result.anchor_velocity[:, 0], np.column_stack([tangent, tangent, vertical]))
    assert all(field.dtype == dtype for field in result if field.dtype.kind == 'f')


@pytest.mark.parametrize('iterations', [1, 5])
@pytest.mark.parametrize('rate', [-1, 0, 1])
def test_boundary_power(dtype, iterations, rate):
    case = _case(dtype)
    case['iterations'] = iterations
    case['rate'][:] = rate
    case['inv_mass'][:] = [0, 2, 1, 1]
    case['position'][0, 0, 0] = -0.
    case['velocity'][:] = [0, 0, .5]
    case['target'][:] = [1, 1, .75]
    case['target_velocity'][:] = [.25, .25, -.5]
    result = pbd_material_anchor_path(**case)
    predicted = np.array([[0, 0, 0], [2, 0, .25], [0, 2, .25], [2, 2, .25]])
    load = np.array([.5, .5, .625]) * (64 / 11)
    forces = np.outer([.5, .25, .25, 0], load)
    final = predicted + np.diag([0, .5, .25, .25]) @ forces
    speed = 2 * (final - case['position'][0])
    midpoint = (final[1] + final[2]) / 2
    material = (speed[1] + speed[2]) / 4
    anchor_speed = material + rate * midpoint
    particle_power = np.trace(forces.T @ speed)
    elastic_power = load @ (case['target_velocity'][0, 0] - anchor_speed)
    _reference_check(result.predicted_position[0], predicted)
    _reference_check(result.position[0], final)
    _reference_check(result.velocity[0], speed)
    _reference_check(result.anchor[0, 0], midpoint / 2)
    _reference_check(result.anchor_velocity[0, 0], anchor_speed)
    _reference_check(result.node_force[0], forces)
    _reference_check(result.multiplier[0, 0], load / 4)
    _reference_check(result.work, [[.5 * (particle_power + elastic_power)]])
    assert result.position[0, 0].tobytes() == case['position'][0, 0].tobytes()
    assert not result.no_response.any()


@pytest.mark.parametrize('iterations', [1, 2, 6])
def test_shared_nodes(dtype, iterations):
    case = _case(dtype, 129, 2)
    case['iterations'] = iterations
    case['faces'][:] = 0
    case['key_weights'][:, 0] = [.5, .5, 0]
    case['key_weights'][:, 1] = [0, .5, .5]
    case['target'][:] = [[1, 0, 0], [1, 1, 0]]
    bias = np.arange(129) / 128
    case['target'][:, 0, 2] = bias
    case['target'][:, 1, 2] = -1
    case['target_velocity'][..., 2] = [2, -1]
    result = pbd_material_anchor_path(**case)
    second = (-1 - bias / 4) * (1 - 16. ** -iterations) * 16 / 15
    first = -4 * (1 + second)
    expected = np.column_stack([first, second])
    displacement = expected @ np.array([[.5, .5, 0, 0], [0, .5, .5, 0]])
    _reference_check(result.multiplier[..., 2], expected)
    _reference_check(result.position[..., 2], displacement)
    _reference_check(result.node_force[..., 2], 4 * displacement)
    _reference_check(result.work, expected * [4, -2])
    _reference_check(result.anchor[..., 2], expected @ np.array([[.5, .25], [.25, .5]]))


def test_edge_load_with_reordered_vertices(dtype):
    case = _case(dtype, 3)
    case['key_weights'][:, 0, 0, 1] = [0, .75, .25]
    case['key_weights'][:, 0, 1, 0] = [0, .25, .75]
    case['time'][:] = 1
    case['rate'][:, 0] = [-1, 0, 1]
    case['target'][:] = [1.5, .5, 1]
    result = pbd_material_anchor_path(**case)
    assert result.face.tolist() == [[0], [1], [1]]
    _reference_check(result.anchor, [[[1.5, .5, 5 / 9]]] * 3)
    _reference_check(result.node_force[..., 2], [[0, 8 / 3, 8 / 9, 0]] * 3)
    _reference_check(result.work[:, 0], [80 / 81, 0, 80 / 81])
    case['key_weights'][:, 0, 1, 0] = [0, .75, .25]
    with pytest.raises(ValueError, match='continuously'):
        pbd_material_anchor_path(**case)


def test_single_span_release(dtype):
    case = _case(dtype)
    case['faces'] = case['faces'][:, :1]
    case['key_weights'] = case['key_weights'][:, :, :1]
    case['key_time'] = case['key_time'][:, :, :2]
    pulled = pbd_material_anchor_path(**case)
    case.update(position=pulled.position, velocity=pulled.velocity)
    case['constraint_valid'][:] = False
    released = pbd_material_anchor_path(**case)
    _reference_check(released.position, pulled.position.astype(float) + .5 * pulled.velocity)
    assert released.face.item() == -1 and released.no_response.item()
    assert not released.multiplier.any() and not released.work.any() and not released.node_force.any()


def test_release_padding_and_support(dtype):
    case = _case(dtype, 4)
    case['constraint_valid'][0] = False
    case['key_weights'][0] = np.nan
    case['valid'][1, 2] = False
    case['inv_mass'][2] = 0
    case['target'][:2] = np.nan
    case['compliance'][3] = 0
    result = pbd_material_anchor_path(**case)
    assert result.face.tolist() == [[-1], [-1], [0], [0]]
    assert result.no_response.tolist() == [[True], [True], [True], [False]]
    for field in (result.work, result.node_force, result.velocity, result.multiplier):
        np.testing.assert_array_equal(field[:3], 0)
    np.testing.assert_array_equal(result.position[:3], result.predicted_position[:3])
    np.testing.assert_array_equal(result.anchor[:2], 0)
    np.testing.assert_array_equal(result.anchor[2], [[.5, .5, 0]])
    _reference_check(result.anchor[3], [[0, 0, 0]])


@pytest.mark.parametrize('field,value', [('key_time', [0, 0, 1]), ('key_time', [0, 1, np.nan]), ('time', np.inf),
                                         ('rate', np.nan), ('faces', [0, 2]), ('triangles', [1, 1, 2]),
                                         ('key_weights', [1, 0, 0]), ('key_weights', [-1, 1, 1]),
                                         ('compliance', -1), ('target_velocity', np.inf)])
def test_invalid_path(field, value):
    case = _case(np.float64)
    case[field][:] = value
    with pytest.raises(ValueError):
        pbd_material_anchor_path(**case)


def _kernel_check(actual, expected, data):
    fixed = ~data['valid'] | (data['inv_mass'] == 0)
    silent = expected.no_response.all(axis=1)
    ratios = {}
    for name, got, ref in zip(expected._fields, actual, expected, strict=True):
        assert got.shape == ref.shape and got.dtype == ref.dtype, name
        if ref.dtype != np.float32:
            np.testing.assert_array_equal(got, ref, strict=True, err_msg=name)
            continue
        if name in ('predicted_position', 'position', 'velocity', 'node_force'):
            exact = np.broadcast_to(silent[:, None], fixed.shape)
            if name != 'node_force':
                exact = exact | fixed
        else:
            exact = expected.no_response
        assert got[exact].tobytes() == ref[exact].tobytes(), name
        error = abs(got.astype(float) - ref)
        ratios[name] = float((error / (16 * np.finfo(np.float32).eps * (1 + abs(ref.astype(float))))).max(initial=0))
        assert ratios[name] <= 1, (name, ratios)


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, tmp_path, monkeypatch):
    from neuron_sim.pbd.boundary.pbd_material_anchor_path import kernel as device

    if request.param == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
        from tests.support.compiled import compile_trn2, instruction_counts

    def execute(data):
        expected = reference(**data)
        model, packed = device.prepare(**data)
        kernel = device.build(model)
        assert kernel.writes == expected._fields and kernel.sbuf_peak <= 212984
        batches = []
        for args in kernel.batches(packed):
            if request.param == 'nki':
                result = kernel.simulate_batch(*args)
            else:
                folder = tmp_path / str(len(batches))
                folder.mkdir()
                neff, result = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
                instruction_counts(folder)
            assert len(result) == 11 and all(field.shape[:2] == (128, 1) for field in result)
            assert result[3].dtype == result[-1].dtype == np.int32 and np.isin(result[-1], [0, 1]).all()
            batches.append(result)
        assert len(batches) == (packed.nenv + 127) // 128
        actual = device.unpack(batches, packed.nenv, model.particles, len(data['faces']))
        _kernel_check(actual, expected, data)
        return actual

    return execute


def test_deforming_tail(run):
    data = _case(np.float32, 129)
    data['iterations'] = 0
    index = np.arange(129)
    data['position'][:, 3, 2] = (index + 1) / 64
    data['velocity'][:, 1, 2] = 1
    data['acceleration'][:, 2, 2] = 4
    data['key_time'][:, 0, 2] = 3
    data['time'][:, 0] = np.where(index % 3 == 0, .5, 2.)
    data['rate'][:, 0] = 2
    result = run(data)
    np.testing.assert_array_equal(result.face[:, 0], index % 3 != 0)
    np.testing.assert_array_equal(result.anchor_velocity[-1, 0], [1, 1, 129 / 64])


def test_reverse_pause_handoff(run):
    data = _case(np.float32, 3)
    data['key_weights'][:, 0, 0, 1] = [0, .75, .25]
    data['key_weights'][:, 0, 1, 0] = [0, .25, .75]
    data['time'][:] = 1
    data['rate'][:, 0] = [-1, 0, 1]
    data['target'][:] = [1.5, .5, 1]
    result = run(data)
    np.testing.assert_array_equal(result.face[:, 0], [0, 1, 1])
    np.testing.assert_allclose(result.work[:, 0], [80 / 81, 0, 80 / 81], rtol=16 * np.finfo(np.float32).eps)


def test_clamped_endpoints(run):
    data = _case(np.float32, 7)
    data['iterations'] = 0
    data['time'][:, 0] = [-1, 0, 0, 1.25, 2, 2, 3]
    data['rate'][:, 0] = [1, -1, 2, 0, -1, 1, -1]
    result = run(data)
    np.testing.assert_array_equal(result.anchor_velocity[:, 0, 0], [0, 0, 2, 0, -1, 0, 0])


def test_release_padding_support(run):
    data = _case(np.float32, 7)
    data['constraint_valid'][0] = False
    for name in ('time', 'rate', 'key_time', 'key_weights'):
        data[name][0] = np.nan
    data['valid'][1:3, 0] = False
    data['position'][1:3, 0] = np.nan
    data['time'][2] = 1.5
    data['inv_mass'][3] = 0
    data['target'][:2] = np.nan
    data['target_velocity'][:2] = np.inf
    data['compliance'][:2] = np.nan
    data['compliance'][4] = 0
    data['inv_mass'][5, 0] = 0
    data['position'][5, 0, 0] = -0.
    result = run(data)
    np.testing.assert_array_equal(result.face[:4, 0], [-1, -1, 1, 0])
    assert result.no_response[3, 0] and np.any(result.node_force[5, 0])


def test_single_span(run):
    data = _case(np.float32)
    data['faces'] = data['faces'][:, :1]
    data['key_time'] = data['key_time'][:, :, :2]
    data['key_weights'] = data['key_weights'][:, :, :1]
    data['rate'][:] = -2
    data['target_velocity'][:] = [.5, -.75, 1]
    assert run(data).work.item() < 0


def test_revisit(run):
    data = _case(np.float32, 7)
    data['faces'] = np.array([[0, 1, 0]])
    data['key_time'] = np.broadcast_to(np.array([-1, 0, 2, 2.5], np.float32), (7, 1, 4))
    endpoints = data['key_weights'][:, :, 0].copy()
    data['key_weights'][:, :, 1, 1] = [0, .25, .75]
    endpoints[:, :, 0] = [0, .75, .25]
    endpoints[:, :, 1] = [1, 0, 0]
    data['key_weights'] = np.concatenate((data['key_weights'], endpoints[:, :, None]), axis=2)
    data['time'][:, 0] = [-.25, 0, .25, 2, 2, 2.25, 3]
    data['rate'][3] = -1
    np.testing.assert_array_equal(run(data).face[:, 0], [0, 1, 1, 1, 0, 0, 0])


@pytest.mark.parametrize('iterations', [1, 3])
def test_shared_dynamic(run, iterations):
    data = _case(np.float32, 7, 2)
    rng = np.random.default_rng(198)
    data['iterations'] = iterations
    data['time'][:, 1] = 1.5
    data['rate'][:, 1] = -.5
    data['inv_mass'][:, 0] = 0
    data['key_time'][::2, 1] = [0, 2, 3]
    data['key_weights'][1::2, 0, 0, 0] = [.5, .25, .25]
    for name in ('velocity', 'acceleration', 'target', 'target_velocity'):
        data[name][:] = rng.uniform(-.5, .5, data[name].shape)
    result = run(data)
    assert np.any(result.node_force[:, 0]) and np.any(result.node_force[:, 3])
