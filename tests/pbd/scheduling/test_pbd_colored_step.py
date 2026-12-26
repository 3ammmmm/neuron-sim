"""Serial checks for color-ordered edge and triangle projection.

Run the same physical batches through NKI or trn2 compiler simulation.
"""

import math
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.pbd.scheduling.pbd_colored_step.reference import pbd_colored_step
from tests.support import compiled


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_case(dtype, edges=(), faces=(), colors=(), nenv=1):
    points = np.array([[0, 0, 0], [2, 0, 0], [4, 0, 0],
                       [0, 1, 0.5], [2, 1, 0], [4, 1, -0.5]], dtype)
    position = np.tile(points, (nenv, 1, 1))
    return dict(timestep=dtype(0.5), position=position, velocity=np.zeros_like(position),
                acceleration=np.zeros_like(position), inv_mass=np.ones(position.shape[:2], dtype),
                valid=np.ones(position.shape[:2], bool), iterations=1,
                endpoints=np.array(edges, np.int32).reshape(-1, 2),
                triangles=np.array(faces, np.int32).reshape(-1, 3),
                rest_length=np.ones((nenv, len(edges)), dtype), rest_area=np.ones((nenv, len(faces)), dtype),
                constraint_valid=np.ones((nenv, len(edges) + len(faces)), bool),
                colors=np.array(colors, np.int32))


def _geometry(points):
    if len(points) == 2:
        length = math.dist(*points)
        if not length:
            return 0, ()
        unit = (points[0] - points[1]) / length
        return length, (unit, -unit)
    base, tip = points[1:] - points[0]
    area = math.sqrt(max(0, (base @ base) * (tip @ tip) - (base @ tip)**2)) / 2
    if not area:
        return 0, ()
    grad_base = ((tip @ tip) * base - (base @ tip) * tip) / (4 * area)
    grad_tip = ((base @ base) * tip - (base @ tip) * base) / (4 * area)
    return area, (-grad_base - grad_tip, grad_base, grad_tip)


def _serial(timestep, position, velocity, acceleration, inv_mass, valid, endpoints, rest_length,
            triangles, rest_area, colors, constraint_valid, iterations):
    start = position.astype(float)
    dt = float(timestep)
    moving = valid & (inv_mass > 0)
    predicted = np.where(valid[..., None], start, 0)
    predicted[moving] += dt * velocity[moving].astype(float) + dt**2 * acceleration[moving].astype(float)
    final = predicted.copy()
    multiplier = np.zeros(constraint_valid.shape)
    total_change = np.zeros_like(multiplier)
    solved = np.zeros_like(constraint_valid)
    topology = [*endpoints, *triangles]
    rest = np.column_stack((rest_length, rest_area)).astype(float)
    order = sorted(range(len(colors)), key=colors.__getitem__)
    for env, current in enumerate(final):
        for _ in range(iterations):
            for slot in order:
                nodes = topology[slot]
                if not constraint_valid[env, slot] or not all(valid[env, nodes]):
                    continue
                value, gradients = _geometry(current[nodes])
                response = sum(float(inv_mass[env, nodes[index]]) * (grad @ grad)
                               for index, grad in enumerate(gradients))
                solved[env, slot] = response > 0
                if response:
                    change = (rest[env, slot] - value) / response
                    multiplier[env, slot] += change
                    total_change[env, slot] += abs(change)
                    for node, grad in zip(nodes, gradients, strict=True):
                        current[node] += change * float(inv_mass[env, node]) * grad
    recovered = np.zeros_like(final)
    recovered[moving] = (final[moving] - start[moving]) / dt
    return (predicted, final, recovered, multiplier, solved), total_change


def _assert_bound(actual, reference, scale, rounds):
    bound = 16 * np.finfo(actual.dtype).eps * rounds * (scale + 1)
    ratio = abs(actual.astype(float) - reference) / bound
    assert np.all(ratio <= 1), ratio.max()


def _reference_check(inputs):
    before = {key: value.copy() for key, value in inputs.items() if isinstance(value, np.ndarray)}
    expected, total_change = _serial(**inputs)
    with np.errstate(all='raise'):
        result = pbd_colored_step(**inputs)
    for key, original in before.items():
        np.testing.assert_array_equal(inputs[key], original, strict=True)
    dtype = inputs['position'].dtype
    np.testing.assert_array_equal(result.solved, expected[-1], strict=True)
    for name, actual, reference in zip(result._fields[:-1], result[:-1], expected[:-1], strict=True):
        assert actual.dtype == dtype and actual.shape == reference.shape
        scale = abs(reference)
        rounds = 1
        if name == 'velocity':
            scale = (abs(expected[1]) + abs(inputs['position'].astype(float))) / float(inputs['timestep'])
        elif name == 'multiplier':
            scale = total_change
            rounds = max(1, inputs['iterations'])
        _assert_bound(actual, reference, scale, rounds)
    stationary = ~inputs['valid'] | (inputs['inv_mass'] == 0)
    delta = result.position[~stationary] - inputs['position'][~stationary]
    np.testing.assert_array_equal(result.velocity[~stationary], delta / inputs['timestep'], strict=True)
    for actual, reference in zip(result[:3], expected[:3], strict=True):
        np.testing.assert_array_equal(actual[stationary], reference[stationary].astype(dtype), strict=True)
    np.testing.assert_array_equal(result.multiplier[expected[3] == 0], 0)
    return result


def test_reference_dependent_colors(dtype):
    inputs = _reference_case(dtype, [(0, 1), (1, 2)], colors=[1, 9])
    forward = _reference_check(inputs)
    np.testing.assert_array_equal(forward.position[0, :3, 0], [0.5, 2.25, 3.25])
    np.testing.assert_array_equal(forward.multiplier, [[-0.5, -0.75]])
    inputs['colors'] = inputs['colors'][::-1]
    reverse = _reference_check(inputs)
    np.testing.assert_array_equal(reverse.position[0, :3, 0], [0.75, 1.75, 3.5])
    assert not np.array_equal(forward.velocity, reverse.velocity)


@pytest.mark.parametrize('nenv, rounds', [(1, 0), (7, 1), (129, 3)])
def test_reference_mesh_permutation(dtype, nenv, rounds):
    inputs = _reference_case(dtype, [(0, 1), (3, 4), (1, 2), (4, 5)],
                             [(0, 2, 3), (1, 2, 5), (1, 3, 4), (0, 2, 5)], [0, 0, 2, 2, 1, 4, 3, 3], nenv)
    rng = np.random.default_rng(18)
    inputs['iterations'] = rounds
    for key in ('velocity', 'acceleration'):
        inputs[key][:] = rng.uniform(-0.25, 0.25, inputs[key].shape)
    inputs['inv_mass'][:] = rng.uniform(0.5, 2, inputs['inv_mass'].shape)
    inputs['inv_mass'][::3, 0] = 0
    inputs['valid'][1::5, 4] = False
    inputs['constraint_valid'][2::4, 2:5] = False
    inputs['rest_length'][:] = rng.uniform(1.5, 2.25, (nenv, 4))
    inputs['rest_area'][:] = rng.uniform(0.75, 1.75, (nenv, 4))
    result = _reference_check(inputs)
    permutation = [1, 0, 3, 2, 4, 5, 7, 6]
    for topology, rest, order in [('endpoints', 'rest_length', [1, 0, 3, 2]),
                                  ('triangles', 'rest_area', [0, 1, 3, 2])]:
        inputs[topology] = inputs[topology][order]
        inputs[rest] = inputs[rest][:, order]
    inputs['colors'] = inputs['colors'][permutation]
    inputs['constraint_valid'] = inputs['constraint_valid'][:, permutation]
    shuffled = _reference_check(inputs)
    for original, actual in zip(result, shuffled, strict=True):
        np.testing.assert_array_equal(actual, original if original.ndim == 3 else original[:, permutation],
                                      strict=True)


@pytest.mark.parametrize('edges, faces', [([(0, 1), (2, 0)], []), ([], [(0, 1, 3), (4, 5, 0)]),
                                          ([(0, 1)], [(2, 3, 0)])])
def test_writers_per_environment(dtype, edges, faces):
    inputs = _reference_case(dtype, edges, faces, [5, 5], 129)
    inputs['inv_mass'][:, 0] = 0
    inputs['inv_mass'][1::2, 0] = 1
    inputs['constraint_valid'][1::4, 0] = False
    inputs['constraint_valid'][3::4, 1] = False
    inputs['valid'][127, 0] = False
    inputs['constraint_valid'][127] = True
    _reference_check(inputs)
    inputs['inv_mass'][128, 0] = 1
    with pytest.raises(ValueError, match='conflicting'):
        pbd_colored_step(**inputs)


def test_disabled_and_degenerate(dtype):
    inputs = _reference_case(dtype, [(0, 1), (3, 4), (4, 5)], [(0, 1, 2), (1, 3, 4)], [0, 0, 0, 1, 1])
    inputs['position'][0, 1] = 0
    inputs['inv_mass'][0, 3:5] = 0
    inputs['valid'][0, 5] = False
    inputs['rest_length'][0, 2] = np.nan
    inputs['constraint_valid'][0, -1] = False
    inputs['rest_area'][0, -1] = np.nan
    result = _reference_check(inputs)
    assert not result.solved.any()
    np.testing.assert_array_equal(result.position, result.predicted_position, strict=True)
    np.testing.assert_array_equal(result.velocity, 0)


def test_reference_empty_schedule(dtype):
    inputs = _reference_case(dtype)
    inputs['acceleration'][:] = 2
    result = _reference_check(inputs)
    np.testing.assert_array_equal(result.velocity, 1)
    assert result.multiplier.shape == (1, 0)


def test_late_degeneracy_preserves_multiplier(dtype):
    inputs = _reference_case(dtype, [(0, 1)], [(0, 3, 4)], [4, 4])
    inputs['inv_mass'][0, 0] = 0
    inputs['rest_length'][:] = 0
    inputs['iterations'] = 2
    result = _reference_check(inputs)
    np.testing.assert_array_equal(result.solved, [[False, True]])
    assert result.multiplier[0, 0] == -2
    assert result.multiplier[0, 1] != 0


def test_conflict_checked_before_rounds(dtype):
    inputs = _reference_case(dtype, [(0, 1), (0, 2)], colors=[0, 0])
    inputs['iterations'] = 0
    inputs['position'][:] = 0
    with pytest.raises(ValueError, match='conflicting'):
        pbd_colored_step(**inputs)


@pytest.mark.parametrize('colors', [[-1], [1.5], [[1]], [], [0, 2], [True]])
def test_invalid_color_table(dtype, colors):
    inputs = _reference_case(dtype, [(0, 1)], colors=[0])
    inputs['colors'] = np.asarray(colors)
    inputs['constraint_valid'][:] = False
    with pytest.raises(ValueError, match='color'):
        pbd_colored_step(**inputs)


@pytest.mark.parametrize('field, value', [('iterations', -1), ('iterations', True), ('timestep', 0),
                                         ('timestep', np.inf), ('rest_area', -1), ('rest_length', np.nan),
                                         ('endpoints', 6), ('triangles', 0)])
def test_invalid_inputs(dtype, field, value):
    inputs = _reference_case(dtype, [(0, 1)], [(0, 1, 3)], [0, 1])
    if isinstance(inputs[field], np.ndarray):
        inputs[field][:] = value
    else:
        inputs[field] = value
    with pytest.raises(ValueError):
        pbd_colored_step(**inputs)


def _kernel_case(nenv, edges, faces, colors, iterations=1):
    points = np.array([[0, 0, 0], [2, 0, 0], [4, 0, 0],
                       [0, 1, 0.5], [2, 1, 0], [4, 1, -0.5]], np.float32)
    position = np.tile(points, (nenv, 1, 1))
    return dict(timestep=np.float32(0.5), position=position, velocity=np.zeros_like(position),
                acceleration=np.zeros_like(position), inv_mass=np.ones(position.shape[:2], np.float32),
                valid=np.ones(position.shape[:2], bool), endpoints=np.array(edges, np.int32).reshape(-1, 2),
                triangles=np.array(faces, np.int32).reshape(-1, 3), colors=np.array(colors, np.int32),
                rest_length=np.ones((nenv, len(edges)), np.float32), rest_area=np.ones((nenv, len(faces)), np.float32),
                constraint_valid=np.ones((nenv, len(colors)), bool), iterations=iterations)


def _kernel_check(inputs, result):
    expected = pbd_colored_step(**inputs)
    stationary = ~inputs['valid'] | (inputs['inv_mass'] == 0)
    np.testing.assert_array_equal(result.solved, expected.solved, strict=True)
    for name, actual, reference in zip(expected._fields[:-1], result[:-1], expected[:-1], strict=True):
        assert actual.shape == reference.shape and actual.dtype == reference.dtype == np.float32
        if name != 'multiplier':
            np.testing.assert_array_equal(actual[stationary], reference[stationary], strict=True)
        else:
            inactive = ~inputs['constraint_valid']
            np.testing.assert_array_equal(actual[inactive], reference[inactive], strict=True)
        scale = abs(reference.astype(float))
        if name == 'velocity':
            scale = (abs(expected.position.astype(float)) + abs(inputs['position'].astype(float))) / inputs['timestep']
        ratio = abs(actual.astype(float) - reference) / (16 * np.finfo(np.float32).eps * (scale + 1))
        assert np.all(ratio <= 1), (name, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))


@pytest.fixture(params=[pytest.param('level1', marks=pytest.mark.simulator),
                        pytest.param('level2', marks=pytest.mark.compiled)])
def run(request, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.pbd.scheduling.pbd_colored_step import kernel

    def launch(inputs, group=1, conflict=False):
        dynamic = inputs.copy()
        static = [dynamic.pop(key) for key in ('endpoints', 'triangles', 'colors')]
        rounds = dynamic.pop('iterations')
        data = kernel.bind(**dynamic)
        batches = []
        if request.param == 'level1':
            with _testing.simulator_only():
                program = kernel.build(*static, data.valid.shape[1], rounds, G=group)
                batches = [program.simulate_batch(*args) for args in program.batches(data)]
        else:
            compiler = compiled.fresh()
            program = kernel.build(*static, data.valid.shape[1], rounds, G=group)
            for args in program.batches(data):
                directory = tmp_path / str(len(list(tmp_path.iterdir())))
                directory.mkdir()
                neff, outputs = compiler.compile_trn2(program.function, *args, artifacts_dir=str(directory),
                                                      simulate_compiled=True)
                size = Path(neff).stat().st_size
                assert size > 0
                batches.append(outputs)
        assert 0 < program.sbuf_peak <= _conv.CAPACITY
        assert len(batches) == (data.nenv + 128 * group - 1) // (128 * group)
        for batch in batches:
            assert batch[4].dtype == np.int32 and np.isin(batch[4], [0, 1]).all()
            assert batch[5].dtype == np.int32 and np.isin(batch[5], [0, 1, 2]).all()
        if conflict:
            with pytest.raises(ValueError, match='conflicting'):
                pbd_colored_step(**inputs)
            with pytest.raises(ValueError, match='conflicting'):
                kernel.unpack(batches, data.nenv, len(static[2]))
            return
        result = kernel.unpack(batches, data.nenv, len(static[2]))
        _kernel_check(inputs, result)
        return result

    return launch


@pytest.mark.parametrize('colors, final, history', [([1, 9], [0.5, 2.25, 3.25], [-0.5, -0.75]),
                                                    ([9, 1], [0.75, 1.75, 3.5], [-0.75, -0.5])])
def test_kernel_dependent_colors(run, colors, final, history):
    result = run(_kernel_case(1, [(0, 1), (1, 2)], [], colors))
    np.testing.assert_allclose(result.position[0, :3, 0], final, rtol=16 * np.finfo(np.float32).eps, atol=0)
    np.testing.assert_allclose(result.multiplier[0], history, rtol=16 * np.finfo(np.float32).eps, atol=0)


def test_first_target_changes_later_group(run):
    inputs = _kernel_case(7, [(0, 1), (1, 2)], [], [0, 11], 2)
    inputs['rest_length'][1::2, 0] = 1.5
    result = run(inputs, group=2)
    assert result.predicted_position[0, 2, 0] == result.predicted_position[1, 2, 0]
    assert result.position[0, 2, 0] != result.position[1, 2, 0]
    assert result.multiplier[0, 1] != result.multiplier[1, 1]


def test_area_reads_committed_edge(run):
    inputs = _kernel_case(7, [(0, 1)], [(0, 1, 3)], [2, 7])
    inputs['timestep'] = np.float32(0.3)
    inputs['position'][:, 3] = [0, 2, 0]
    inputs['inv_mass'][:, [0, 3]] = 0
    inputs['inv_mass'][:, 1] = 3
    inputs['rest_length'][1::2] = 1.5
    inputs['rest_area'][:] = 1.25
    result = run(inputs)
    assert result.solved.all()
    expected = (inputs['rest_area'][:, 0] - inputs['rest_length'][:, 0]) / 3
    np.testing.assert_allclose(result.multiplier[:, 1], expected, rtol=16 * np.finfo(np.float32).eps, atol=0)


def test_kernel_mesh_permutation(run):
    inputs = _kernel_case(7, [(0, 1), (3, 4)], [(0, 2, 3), (1, 4, 5)], [3, 3, 8, 8], 2)
    rng = np.random.default_rng(118)
    for name in ('velocity', 'acceleration'):
        inputs[name][:] = rng.uniform(-0.25, 0.25, inputs[name].shape)
    inputs['inv_mass'][:] = rng.uniform(0.5, 2, (7, 6))
    inputs['rest_length'][:] = rng.uniform(1.5, 2.25, (7, 2))
    inputs['rest_area'][:] = rng.uniform(0.75, 1.75, (7, 2))
    inputs['inv_mass'][::2, 0] = 0
    inputs['constraint_valid'][2::3, 1:3] = False
    original = run(inputs)
    for name in ('endpoints', 'triangles'):
        inputs[name] = inputs[name][::-1]
    for name in ('rest_length', 'rest_area'):
        inputs[name] = inputs[name][:, ::-1]
    order = [1, 0, 3, 2]
    inputs['constraint_valid'] = inputs['constraint_valid'][:, order]
    shuffled = run(inputs)
    for before, after in zip(original, shuffled, strict=True):
        np.testing.assert_array_equal(after, before if before.ndim == 3 else before[:, order], strict=True)


def test_mixed_shared_tail(run):
    inputs = _kernel_case(129, [(0, 1)], [(2, 3, 0)], [5, 5])
    inputs['inv_mass'][::2, 0] = 0
    inputs['constraint_valid'][1::4, 0] = False
    inputs['constraint_valid'][3::4, 1] = False
    inputs['valid'][127, 0] = False
    inputs['constraint_valid'][127] = True
    inputs['rest_length'][-1] = 1.75
    inputs['rest_area'][-1] = 0.5
    result = run(inputs)
    assert not result.solved[127].any() and result.solved[-1].all()
    assert not np.array_equal(result.position[0], result.position[-1])


def test_last_round_degenerate(run):
    inputs = _kernel_case(7, [(0, 1), (1, 2)], [], [1, 2], 3)
    inputs['rest_length'][:, 0] = 0
    inputs['constraint_valid'][:, 1] = False
    inputs['rest_length'][:, 1] = np.nan
    inputs['inv_mass'][1] = 0
    result = run(inputs)
    assert not result.solved.any()
    np.testing.assert_array_equal(result.multiplier[0], [-1, 0])
    np.testing.assert_array_equal(result.position[1], inputs['position'][1])


def test_zero_rounds(run):
    inputs = _kernel_case(7, [(0, 1)], [(1, 2, 3)], [1, 2], 0)
    inputs['acceleration'][:] = [1, 2, -3]
    inputs['velocity'][:] = [2, -3, 1]
    inputs['inv_mass'][:, 1] = 0
    inputs['valid'][:, 4] = False
    result = run(inputs, group=2)
    np.testing.assert_array_equal(result.position, result.predicted_position, strict=True)
    assert not result.solved.any() and not result.multiplier.any()


def test_conflict_even_without_rounds(run):
    inputs = _kernel_case(7, [(0, 1)], [(2, 3, 0)], [5, 5], 0)
    inputs['inv_mass'][:-1, 0] = 0
    inputs['position'][-1] = 0
    run(inputs, conflict=True)


def test_kernel_empty_schedule(run):
    inputs = _kernel_case(1, [], [], [], 2)
    inputs['acceleration'][:] = 2
    result = run(inputs)
    assert result.multiplier.shape == (1, 0)
    np.testing.assert_array_equal(result.velocity, 1)


@pytest.mark.simulator
def test_level1_checked_entry():
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.pbd.scheduling.pbd_colored_step import kernel

    inputs = _kernel_case(7, [(0, 1)], [(0, 2, 3)], [1, 5], 2)
    inputs['rest_area'][0] = np.nan
    inputs['valid'][0, 3] = False
    with _testing.simulator_only():
        result = kernel.pbd_colored_step(**inputs)
    _kernel_check(inputs, result)
    inputs['valid'][0, 3] = True
    with pytest.raises(ValueError, match='rest values'):
        kernel.pbd_colored_step(**inputs)
    inputs['triangles'][0, 1] = 0
    with pytest.raises(ValueError, match='distinct'):
        kernel.pbd_colored_step(**inputs)
