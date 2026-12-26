"""Signed frame comparisons against independent float64 Rodrigues matrices.

Run identical open-chain histories through both device simulators and the reference.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.cable.core.cable_frame_transport.reference import run
from neuron_sim.cable.core.cable_frame_transport import reference as numpy_ref
from tests.support import compiled as compiled_support

EDGES = np.array([[0, 1], [1, 2], [2, 3], [3, 4]])
SPACE = np.array([[0, 0, 0], [2, 0, 0], [2, 1, 1], [1, 2, 3], [1, 2, 5]])
LINE = np.array([[0, 0, 0], [1, 0, 0], [3, 0, 0], [4, 0, 0], [7, 0, 0]])


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def reference_check(actual, expected, dtype):
    expected = np.asarray(expected, np.float64)
    assert actual.dtype == dtype and actual.shape == expected.shape
    bound = 16 * float(np.finfo(dtype).eps) * (1 + np.abs(expected))
    ratio = np.abs(actual.astype(float) - expected) / bound
    assert ratio.max() <= 1, (ratio.max(), actual, expected)


def unit(vector):
    return vector / np.linalg.norm(vector)


def matrix(axis, angle):
    first, second, third = axis
    skew = np.array([[0, -third, second], [third, 0, -first], [-second, first, 0]])
    return np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * (skew @ skew)


def reference(points, seed, phase):
    tangents = np.array([unit(delta) for delta in np.diff(points.astype(float), axis=0)])
    radial = unit(seed - tangents[0] * np.dot(seed, tangents[0]))
    frames = []
    for index, axis in enumerate(tangents):
        if index:
            before = tangents[index - 1]
            normal = np.cross(before, axis)
            if np.linalg.norm(normal):
                angle = np.arctan2(np.linalg.norm(normal), before @ axis)
                radial = matrix(unit(normal), angle) @ radial
        director = matrix(axis, float(phase[index])) @ radial
        frames.append([axis, radial, director, np.cross(axis, director)])
    return np.array(frames)


def compare(result, expected, dtype):
    for index, field in enumerate(result[:4]):
        reference_check(field, expected[:, :, index], dtype)
    np.testing.assert_array_equal(result.frame_valid, np.ones(expected.shape[:2], bool), strict=True)


@pytest.mark.parametrize('points', [LINE, SPACE], ids=['straight', 'spatial'])
@pytest.mark.parametrize('angles', [[0] * 4, [0.4, -0.6, 1.7, 0.1], [-1, 2.8, -2.9, 2.6]])
def test_chain(dtype, points, angles):
    position = points[None].astype(dtype)
    seed = np.array([2, -3, 4], dtype)
    phase = np.array(angles, dtype)
    result = run(position, EDGES, seed, phase)
    compare(result, reference(position[0], seed, phase)[None], dtype)
    np.testing.assert_array_equal(result.hinge_valid, [[False, True, True, True, False]], strict=True)
    delta = np.diff(phase.astype(float))
    reference_check(result.twist, np.pad(np.arctan2(np.sin(delta), np.cos(delta)), 1)[None], dtype)


def test_corotating_shuffled_chains(dtype):
    rng = np.random.default_rng(1609)
    rotations = np.array([matrix(unit(axis), rng.uniform(-np.pi, np.pi)) for axis in rng.normal(size=(129, 3))])
    points = np.vstack([SPACE, LINE[:3]])
    position = (points @ rotations.transpose(0, 2, 1)).astype(dtype)
    seeds = (np.array([[0, 1, 2], [0, -1, 1]]) @ rotations.transpose(0, 2, 1)).astype(dtype)
    phases = rng.uniform(-1.5, 1.5, (129, 6)).astype(dtype)
    edges = np.vstack([EDGES, EDGES[:2] + 5])
    expected = np.array([np.vstack([reference(nodes[:5], seed[0], spin[:4]), reference(nodes[5:], seed[1], spin[4:])])
                         for nodes, seed, spin in zip(position, seeds, phases, strict=True)])
    twist = np.zeros((129, 8))
    twist[:, [1, 2, 3, 6]] = np.diff(phases.astype(float), axis=1)[:, [0, 1, 2, 4]]
    for order in (np.arange(6), [5, 3, 4, 1, 0, 2]):
        result = run(position, edges[order], seeds, phases[:, order])
        compare(result, expected[:, order], dtype)
        reference_check(result.twist, twist, dtype)
        np.testing.assert_array_equal(result.hinge_valid, twist != 0, strict=True)


@pytest.mark.parametrize('sign', [-1, 1])
def test_reference_history(dtype, sign):
    previous = None
    for step, magnitude in enumerate([2.8, 3.3, 5, 7, 9, 10, 8.9]):
        rotation = matrix(np.array([0, 0, 1]), 0.12 * step)
        position = (SPACE @ rotation.T).astype(dtype)
        seed = rotation[:, 1].astype(dtype)
        phase = np.array([0, sign * magnitude, 0, 0.2], dtype)
        result = run(position[None], EDGES, (-1)**step * seed, phase, previous)
        compare(result, reference(position, seed, phase)[None], dtype)
        reference_check(result.twist, np.pad(np.diff(phase.astype(float)), 1)[None], dtype)
        previous = result


def test_collapsed_segments(dtype):
    position = np.tile(LINE.astype(dtype), (3, 1, 1))
    position[0, 1] = position[0, 0]
    position[1, 2] = position[1, 1]
    position[2] = 0
    result = run(position, EDGES, [0, 1, 0])
    valid = np.array([[0, 1, 1, 1], [1, 0, 1, 1], [0, 0, 0, 0]], bool)
    np.testing.assert_array_equal(result.frame_valid, valid, strict=True)
    np.testing.assert_array_equal(result.hinge_valid, np.pad(valid[:, 1:] & valid[:, :-1], ((0, 0), (1, 1))))
    for field, axis in zip(result[:4], np.eye(3, dtype=dtype)[[0, 1, 1, 2]], strict=True):
        np.testing.assert_array_equal(field, valid[..., None] * axis, strict=True)
    np.testing.assert_array_equal(result.twist, 0)


def test_fold(dtype):
    position = np.array([[[0, 0, 0], [1, 0, 0], [0, 0.00001, 0], [-1, 0, 0]]], dtype)
    seed = np.array([0, 1, 1], dtype)
    phase = np.array([0, 0.7, -0.5], dtype)
    result = run(position, EDGES[:3], seed, phase)
    compare(result, reference(position[0], seed, phase)[None], dtype)
    reference_check(result.twist, [[0, 0.7, -1.2, 0]], dtype)
    position[0, 2] = 0
    folded = run(position, EDGES[:3], seed, phase)
    np.testing.assert_array_equal(folded.hinge_valid, [[False, False, True, False]])
    reference_check(folded.reference, np.tile(unit(seed.astype(float)), (1, 3, 1)), dtype)
    reference_check(folded.twist, [[0, 0, -1.2, 0]], dtype)
    continued = run(position, EDGES[:3], seed, phase, result)
    projected = unit(np.array([0, -1 / np.hypot(1, 0.00001), 1]))
    reference_check(continued.reference[:, 1:], np.tile(projected, (1, 2, 1)), dtype)


def test_history_does_not_flip_interior(dtype):
    previous = run(LINE[None].astype(dtype), EDGES, [0, 1, 0])
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 0.1, 0], [-1, 0.2, 0], [-2, 0.3, 0]], dtype)
    seed = np.array([0, 1, 0], dtype)
    result = run(points[None], EDGES, seed, previous=previous)
    compare(result, reference(points, seed, np.zeros(4))[None], dtype)
    reference_check(result.twist, np.zeros((1, 5)), dtype)


def test_axial_seed(dtype):
    position = LINE[None].astype(dtype)
    empty = run(position, EDGES, [1, 0, 0])
    for field in empty[1:]:
        np.testing.assert_array_equal(field, 0)
    previous = run(position, EDGES, [0, 0, -1])
    result = run(position, EDGES, [1, 0, 0], previous=previous)
    reference_check(result.reference, np.tile([0, 0, -1], (1, 4, 1)), dtype)


def test_closed_chain(dtype):
    with pytest.raises(ValueError, match='open'):
        run(SPACE[None].astype(dtype), np.array([[0, 1], [1, 0]]), [0, 1, 0])


@pytest.fixture(scope='module', params=['nki', pytest.param('compiler', marks=pytest.mark.compiled)])
def execute(request, tmp_path_factory):
    from neuron_sim.cable.core.cable_frame_transport import kernel as cable

    if request.param == 'nki':
        return cable.run
    compiler = compiled_support.fresh()

    def compiled(position, edges, initial, spin=0, previous=None):
        kernel = cable.build(position.shape[1], edges)
        data = cable.inputs(position, edges, initial, spin, previous)
        chunks = []
        for args in kernel.batches(data):
            directory = tmp_path_factory.mktemp('transport')
            neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(directory),
                                                  simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            batch = []
            for name, output in zip(kernel.writes, outputs, strict=True):
                host = getattr(data, name)
                if host.dtype == np.bool_:
                    assert output.dtype == np.int32 and np.isin(output, [0, 1]).all()
                else:
                    assert output.dtype == np.float32
                batch.append(output.reshape(128, *host.shape[1:]).astype(host.dtype))
            chunks.append(batch)
        return cable.CableFrames(*(np.concatenate(parts)[:len(position)] for parts in zip(*chunks, strict=True)))

    return compiled


def kernel_check(actual, expected):
    from neuron_sim.cable.core.cable_frame_transport import kernel as cable

    for name, got, want in zip(cable.BINDING.writes, actual, expected, strict=True):
        assert got.shape == want.shape and got.dtype == want.dtype
        if want.dtype == np.bool_:
            np.testing.assert_array_equal(got, want)
        else:
            assert got.dtype == np.float32 and np.isfinite(got).all()
            error = np.abs(got.astype(float) - want)
            ratio = error / (16 * float(np.finfo(np.float32).eps) * (1 + np.abs(want.astype(float))))
            assert ratio.max() <= 1, (name, ratio.max(), np.unravel_index(ratio.argmax(), got.shape))
    np.testing.assert_array_equal(actual.twist[~actual.hinge_valid], 0)
    for field in actual[1:4]:
        np.testing.assert_array_equal(field[~actual.frame_valid], 0)


CASES = ('straight', 'space', 'collapsed-root', 'collapsed-middle', 'all-zero', 'fold', 'near-fold',
         'axial', 'lost-seed', 'old-at-fold', 'restart', 'positive-wrap', 'negative-wrap', 'interior',
         'rotating', 'reset-history', 'tiny', 'large')


def scene(step):
    rng = np.random.default_rng(116)
    position = np.tile(LINE.astype('f'), (129, 1, 1))
    initial = np.tile(np.array([0, 1, 1], 'f'), (129, 1, 1))
    spin = rng.uniform(-1.4, 1.4, (129, 4)).astype('f')
    position[1] = SPACE
    position[2, 1] = position[2, 0]
    position[3, 2] = position[3, 1]
    position[4] = 0
    position[5:7, 2:] = [[0, 0, 0], [-1, 0, 0], [-2, 0, 0]]
    position[6, 2, 1] = 1e-5
    initial[7] = [1, 0, 0]
    if step:
        initial[8] = [1, 0, 0]
        position[9] = position[5]
        position[10, 2] = position[10, 1]
        initial[10] = [1, 0, 0]
        position[13] = [[0, 0, 0], [1, 0, 0], [0, .1, 0], [-1, .2, 0], [-2, .3, 0]]
    else:
        position[9] = position[6]
    magnitude = (2.8, 3.4, 5.2)[step]
    spin[11, :] = [0, magnitude, 0, .2]
    spin[12] = -spin[11]
    spin[15] = spin[11]
    if step == 1:
        position[15, 1] = position[15, 0]
    position[14] = SPACE @ matrix(np.array([0, 0, 1]), .12 * step).T
    position[16] *= 2.**-90
    position[17] *= 2.**90
    for index in range(len(CASES), 129):
        rotation = matrix(np.array([0, 0, 1]), rng.uniform(-3, 3) + step * .1)
        position[index] = SPACE @ rotation.T
        initial[index] = rotation[:, 1]
    initial *= (-1)**step
    return position, EDGES, initial, spin


@pytest.fixture(scope='module')
def history(execute):
    actual = expected = None
    frames = []
    for step in range(3):
        args = scene(step)
        actual = execute(*args, previous=actual)
        expected = numpy_ref.run(*args, previous=expected)
        frames.append((actual, expected))
    return frames


@pytest.mark.simulator
@pytest.mark.parametrize('index', range(len(CASES)), ids=CASES)
def test_kernel_history(history, index):
    from neuron_sim.cable.core.cable_frame_transport import kernel as cable

    for actual, expected in history:
        kernel_check(cable.CableFrames(*(field[index] for field in actual)), [field[index] for field in expected])


@pytest.mark.simulator
def test_batch_boundary(history, execute):
    for actual, expected in history:
        kernel_check(actual, expected)
        assert not np.array_equal(actual.director[128], actual.director[0])
    final = history[-1][0]
    assert final.twist[11, 1] > np.pi and final.twist[12, 1] < -np.pi
    assert -np.pi < final.twist[15, 1] < 0
    position, edges, initial, spin = scene(2)
    position[128, 2] = position[128, 1]
    actual = execute(position, edges, initial, spin, history[1][0])
    kernel_check(actual, numpy_ref.run(position, edges, initial, spin, history[1][1]))
    assert final.frame_valid[128, 1] and not actual.frame_valid[128, 1]
    for before, after in zip(final, actual, strict=True):
        np.testing.assert_array_equal(before[:128], after[:128])


@pytest.mark.simulator
def test_shuffled_chains(execute):
    position = np.tile(np.vstack([SPACE, LINE[:3]]).astype('f'), (7, 1, 1))
    position[3, 2] = position[3, 1]
    edges = np.vstack([EDGES, EDGES[:2] + 5])[[5, 3, 4, 1, 0, 2]]
    initial = np.array([[0, 1, 2], [0, -1, 1]], 'f')
    spin = np.random.default_rng(122).uniform(-2, 2, (7, 6)).astype('f')
    kernel_check(execute(position, edges, initial, spin), numpy_ref.run(position, edges, initial, spin))


@pytest.mark.simulator
def test_independent_rotation(execute):
    position = SPACE[None].astype('f')
    initial = np.array([2, -3, 4], 'f')
    spin = np.array([.4, -.6, 1.7, .1], 'f')
    actual = execute(position, EDGES, initial, spin)
    kernel_check(actual, numpy_ref.run(position, EDGES, initial, spin))
    expected = reference(position[0], initial, spin)
    for column, field in enumerate(actual[:4]):
        np.testing.assert_allclose(field[0], expected[:, column], atol=16 * np.finfo('f').eps, rtol=0)


@pytest.mark.simulator
def test_nki_rejects_cycle():
    from neuron_sim.cable.core.cable_frame_transport import kernel as cable

    with pytest.raises(ValueError, match='open'):
        cable.run(LINE[None].astype('f'), np.array([[0, 1], [1, 0]]), [0, 1, 0])
