"""Independent transitive closure and per-island scalar dual solves, then two-level frame replay against the standalone float32 island solver."""

from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.solver.pgs.pgs_island_step.reference import pgs_island_step
from neuron_sim.solver.pgs.pgs_island_step.reference import IslandStep
from neuron_sim.solver.pgs.pgs_island_step.reference import pgs_island_step as reference
from tests.constraint.core.test_efc_jac import compile_program

exact = np.testing.assert_array_equal


def _scene(dtype, nenv=1):
    rng = np.random.default_rng(630)
    pairs = [(0, 2), (4, 0), (2, 1), (3, 4), (1, 3), (1, 0), (0, 5), (4, 3)]
    shape = (nenv, len(pairs))
    ends = np.tile(pairs, (nenv, 1, 1))
    active = np.ones(shape, bool)
    active[:, 4] = False
    active[1::3, 4] = True
    active[2::5, 2] = False
    active[3::7] = False
    active[4::7] = True
    mass = np.tile([0, 1, .5, 1.25, .75, 0, 1], (nenv, 1)).astype(dtype)
    inertia = np.tile([[1, .25, 0], [.25, .75, -.125], [0, -.125, 1.5]], (nenv, 7, 1, 1)).astype(dtype)
    inertia[:, [0, 5]] = 0
    inertia[5::7, 2] = 0
    mass[6::7, 3] = 0
    cvel = rng.normal(0, .3, (nenv, 7, 6)).astype(dtype)
    jac = rng.normal(0, .5, (*shape, 2, 6)).astype(dtype)
    bias = rng.normal(0, .5, shape).astype(dtype)
    unilateral = rng.random(shape) < .4
    return cvel, mass, inertia, ends, jac, bias, active, unilateral


def _reference(cvel, mass, inertia, ends, jac, bias, active, unilateral, iterations):
    count = len(mass)
    inverse = np.zeros((cvel.size, cvel.size))
    for body in range(count):
        start = body * 6
        inverse[start:start + 3, start:start + 3] = inertia[body]
        inverse[start + 3:start + 6, start + 3:start + 6] = np.eye(3) * mass[body]
    movable = inverse.reshape(count, 6, -1).any(axis=(1, 2))
    reach = np.diag(movable)
    for first, second in ends[active]:
        reach[first, second] = reach[second, first] = movable[first] and movable[second]
    for pivot in range(count):
        reach |= np.outer(reach[:, pivot], reach[pivot])
    owners = np.where(movable, reach.argmax(axis=1), -1)
    labels = np.full(len(active), -1)
    impulse = np.zeros(len(active))
    changes = np.zeros((iterations, len(active)))
    scales = np.zeros_like(changes)
    free = cvel.astype(np.float64).ravel()
    final = free.copy()
    for owner in np.unique(owners[movable]):
        rows = [row for row in np.flatnonzero(active) if owner in owners[ends[row]]]
        labels[rows] = owner
        basis = np.zeros((len(rows), cvel.size))
        for slot, row in enumerate(rows):
            for side, body in enumerate(ends[row]):
                basis[slot, 6 * body:6 * body + 6] = jac[row, side]
        response = inverse @ basis.T
        matrix = basis @ response
        rhs = -bias[rows].astype(float) - basis @ free
        for step in range(iterations):
            for slot, row in enumerate(rows):
                if matrix[slot, slot] == 0:
                    continue
                other = sum(matrix[slot, col] * impulse[index] for col, index in enumerate(rows) if col != slot)
                value = (rhs[slot] - other) / matrix[slot, slot]
                if unilateral[row]:
                    value = max(0., value)
                changes[step, row] = value - impulse[row]
                scales[step, row] = abs(value) + abs(impulse[row])
                impulse[row] = value
        final += response @ impulse[rows]
    return owners, labels, impulse, changes, final.reshape(cvel.shape), scales


def _reference_check(data, iterations):
    result = pgs_island_step(*data, iterations)
    refs = [_reference(*inputs, iterations) for inputs in zip(*data, strict=True)]
    owners, labels, impulse, changes, velocity, scales = map(np.stack, zip(*refs, strict=True))
    exact(result.body_island, owners)
    exact(result.row_island, labels)
    exact(result.impulse[labels < 0], 0)
    exact(result.delta.transpose(0, 2, 1)[labels < 0], 0)
    exact(result.cvel[owners < 0], data[0][owners < 0])
    for field, expected, scale in [('impulse', impulse, abs(impulse) + 1), ('cvel', velocity, abs(velocity) + 1),
                                   ('delta', changes, (scales + 1) * np.arange(1, iterations + 1)[None, :, None])]:
        actual = getattr(result, field)
        assert actual.dtype == data[0].dtype and actual.shape == expected.shape
        ratio = abs(actual.astype(float) - expected) / (16 * np.finfo(actual.dtype).eps * scale)
        peak = ratio.max(initial=0.)
        assert peak <= 1
    return result


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('iterations', [0, 1, 2, 5])
def test_mixed_batch(dtype, nenv, iterations):
    data = _scene(dtype, nenv)
    inactive = ~data[6]
    data[3][inactive] = [-9, 999]
    data[4][inactive] = np.nan
    data[5][inactive] = np.nan
    before = [array.copy() for array in data]
    _reference_check(data, iterations)
    for actual, original in zip(data, before, strict=True):
        exact(actual, original)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_shared_support_and_bridge(dtype):
    data = _scene(dtype)
    split = _reference_check(data, 3)
    exact(split.body_island, [[-1, 1, 1, 3, 3, -1, 6]])
    exact(split.row_island, [[1, 3, 1, 3, -1, 1, -1, 3]])
    exact(split.cvel[:, 6], data[0][:, 6])
    data[6][0, 4] = True
    merged = _reference_check(data, 3)
    exact(merged.body_island, [[-1, 1, 1, 1, 1, -1, 6]])
    exact(merged.row_island, [[1, 1, 1, 1, 1, 1, -1, 1]])
    data[6][0, 4] = False
    for original, restored in zip(split, _reference_check(data, 3), strict=True):
        exact(original, restored)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_tail_island_isolation(dtype):
    data = _scene(dtype, 129)
    data[6][-1] = data[6][0]
    before = _reference_check(data, 4)
    data[7][-1, 0] = False
    data[5][-1, 0] += 2
    after = _reference_check(data, 4)
    for original, changed in zip(before, after, strict=True):
        exact(original[:-1], changed[:-1])
    assert np.any(before.cvel[-1, 2] != after.cvel[-1, 2])
    exact(before.cvel[-1, 3:], after.cvel[-1, 3:])
    exact(before.impulse[-1, [1, 3, 7]], after.impulse[-1, [1, 3, 7]])
    exact(before.delta[-1, :, [1, 3, 7]], after.delta[-1, :, [1, 3, 7]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_projection_and_reordering(dtype):
    cvel = np.zeros((1, 3, 6), dtype)
    mass = np.array([[0, 1, 1]], dtype)
    inertia = np.zeros((1, 3, 3, 3), dtype)
    ends = np.array([[[0, 1], [1, 2]]])
    jac = np.zeros((1, 2, 2, 6), dtype)
    jac[..., 3] = [-1, 1]
    data = (cvel, mass, inertia, ends, jac, np.array([[-1, 5]], dtype),
            np.array([[True, True]]), np.array([[True, False]]))
    result = _reference_check(data, 2)
    exact(result.delta, [[[1, -2], [-1, -.5]]])
    exact(result.impulse, [[0, -2.5]])
    exact(result.cvel[..., 3], [[0, 2.5, -2.5]])
    reverse = _reference_check((*data[:3], *(array[:, ::-1] for array in data[3:])), 1)
    exact(reverse.impulse, [[-2.5, 0]])
    exact(reverse.body_island, result.body_island)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_rewired_rotating_bodies(dtype):
    cvel = np.zeros((2, 4, 6), dtype)
    cvel[:, 0, 2] = 3
    mass = np.zeros((2, 4), dtype)
    inertia = np.zeros((2, 4, 3, 3), dtype)
    inertia[:, 1:, 2, 2] = 1
    ends = np.array([[[0, 2], [2, 1]], [[0, 2], [3, 1]]])
    jac = np.zeros((2, 2, 2, 6), dtype)
    jac[..., 2] = [-1, 1]
    mask = np.ones((2, 2), bool)
    result = _reference_check((cvel, mass, inertia, ends, jac, np.zeros((2, 2), dtype), mask, mask), 1)
    exact(result.body_island, [[-1, 1, 1, 3], [-1, 1, 2, 1]])
    exact(result.row_island, [[1, 1], [2, 1]])
    exact(result.impulse, [[3, 1.5], [3, 0]])
    exact(result.cvel[..., 2], [[3, 1.5, 1.5, 0], [3, 0, 3, 0]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('width', [0, 8])
def test_no_response(dtype, width):
    scene = _scene(dtype)
    data = (*scene[:3], *(array[:, :width] for array in scene[3:]))
    data[4].fill(0)
    result = _reference_check(data, 3)
    exact(result.cvel, data[0])
    exact(result.impulse, 0)
    exact(result.delta, 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_negative_budget(dtype):
    with pytest.raises(ValueError, match='iterations'):
        pgs_island_step(*_scene(dtype), -1)


def _check(actual, expected, frame):
    exact(actual.body_island, expected.body_island)
    exact(actual.row_island, expected.row_island)
    fixed = expected.body_island < 0
    exact(actual.cvel[fixed].view('u4'), frame[0][fixed].view('u4'))
    silent = (expected.row_island < 0) | ~(frame[4] != 0).any(axis=(2, 3))
    exact(actual.impulse[silent].view('u4'), 0)
    exact(actual.delta.transpose(0, 2, 1)[silent].view('u4'), 0)
    current = np.cumsum(expected.delta.astype(float), axis=1)
    previous = current - expected.delta
    rounds = np.arange(1, current.shape[1] + 1)[None, :, None]
    scales = (abs(expected.impulse.astype(float)) + 1, (abs(current) + abs(previous) + 1) * rounds,
              abs(expected.cvel.astype(float)) + 1)
    for name, scale in zip(IslandStep._fields[2:], scales, strict=True):
        value, want = getattr(actual, name), getattr(expected, name)
        assert value.dtype == want.dtype == np.float32 and value.shape == want.shape
        assert np.isfinite(value).all()
        error = abs(value.astype(float) - want)
        ratio = error / (16 * np.finfo(np.float32).eps * scale)
        assert ratio.max(initial=0.) <= 1


@pytest.fixture(params=['nki', 'trn2'])
def run(request, tmp_path):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.runtime import conv as _conv

    launches = 0

    def replay(kernel, frame, iterations):
        nonlocal launches
        count = len(frame[0])
        data = SimpleNamespace(nenv=count, **dict(zip(kernel.reads, frame, strict=True)))
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        batches = []
        for args in kernel.batches(data):
            if request.param == 'nki':
                with _testing.simulator_only():
                    outputs = kernel.simulate_batch(*args)
            else:
                folder = tmp_path / str(launches)
                folder.mkdir()
                outputs, seconds, counts = compile_program(kernel, args, folder)
                assert counts['TENSOR_TENSOR'] > 0
            batches.append(dict(zip(kernel.output_names, outputs, strict=True)))
            launches += 1
        assert len(batches) == (count + 127) // 128
        expected = reference(*frame, iterations)
        fields = []
        for name, want in zip(IslandStep._fields, expected, strict=True):
            dtype = np.int32 if name.endswith('_island') else np.float32
            if want.size:
                parts = [batch[name] for batch in batches]
                assert all(part.dtype == dtype and part.shape[:2] == (128, 1) for part in parts)
                fields.append(np.concatenate(parts)[:count].reshape(want.shape))
            else:
                assert name not in kernel.output_names
                fields.append(np.empty(want.shape, dtype))
        result = IslandStep(*fields)
        _check(result, expected, frame)
        return result

    return replay


@pytest.mark.simulator
@pytest.mark.compiled
def test_bridge_and_support(run):
    from neuron_sim.solver.pgs.pgs_island_step import kernel as pgs_island_step

    frame = _scene(np.float32)
    kernel = pgs_island_step.build(bodies=7, rows=8, iterations=3)
    split = run(kernel, frame, 3)
    exact(split.body_island, [[-1, 1, 1, 3, 3, -1, 6]])
    exact(split.row_island, [[1, 3, 1, 3, -1, 1, -1, 3]])
    frame[6][0, 4] = True
    merged = run(kernel, frame, 3)
    exact(merged.body_island, [[-1, 1, 1, 1, 1, -1, 6]])
    exact(merged.row_island, [[1, 1, 1, 1, 1, 1, -1, 1]])
    frame[6][0, 4] = False
    for before, after in zip(split, run(kernel, frame, 3), strict=True):
        exact(before, after)


@pytest.mark.simulator
@pytest.mark.compiled
def test_cross_batch(run):
    from neuron_sim.solver.pgs.pgs_island_step import kernel as pgs_island_step

    frame = _scene(np.float32, 129)
    kernel = pgs_island_step.build(bodies=7, rows=8, iterations=3)
    frame[6][-1] = frame[6][0]
    original = run(kernel, frame, 3)
    frame[7][-1, 0] = False
    frame[5][-1, 0] += 2
    changed = run(kernel, frame, 3)
    for old, new in zip(original, changed, strict=True):
        exact(old[:-1], new[:-1])
    assert np.any(original.cvel[-1, 2] != changed.cvel[-1, 2])
    exact(original.cvel[-1, 3:], changed.cvel[-1, 3:])
    order = np.roll(np.arange(129), 1)
    reordered = run(kernel, tuple(array[order] for array in frame), 3)
    for before, after in zip(changed, reordered, strict=True):
        exact(before[order], after)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('iterations', [0, 2])
def test_rewire_and_padding(run, iterations):
    from neuron_sim.solver.pgs.pgs_island_step import kernel as pgs_island_step

    frame = _scene(np.float32, 7)
    frame[3][::2, 3] = [6, 1]
    frame[3][~frame[6]] = [-9, 999]
    frame[4][~frame[6]] = np.nan
    frame[5][~frame[6]] = np.nan
    kernel = pgs_island_step.build(bodies=7, rows=8, iterations=iterations)
    result = run(kernel, frame, iterations)
    exact(result.cvel[3], frame[0][3])
    if not iterations:
        exact(result.cvel, frame[0])
        exact(result.impulse, 0)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('rows', [0, 8])
def test_zero_response(run, rows):
    from neuron_sim.solver.pgs.pgs_island_step import kernel as pgs_island_step

    data = _scene(np.float32, 7)
    frame = (*data[:3], *(array[:, :rows] for array in data[3:]))
    frame[1].fill(0)
    frame[4][..., :3] = 0
    frame[0][:, 2, 0] = -0.
    result = run(pgs_island_step.build(bodies=7, rows=rows, iterations=2), frame, 2)
    exact(result.cvel.view('u4'), frame[0].view('u4'))
    exact(result.impulse.view('u4'), 0)
    exact(result.delta.view('u4'), 0)
    if rows:
        exact(result.row_island[0, 2], 1)


@pytest.mark.simulator
@pytest.mark.compiled
def test_projection_and_commit(run):
    from neuron_sim.solver.pgs.pgs_island_step import kernel as pgs_island_step

    frame = (np.zeros((1, 3, 6), 'f'), np.array([[0, 1, 1]], 'f'), np.zeros((1, 3, 3, 3), 'f'),
             np.array([[[0, 1], [1, 2]]]), np.zeros((1, 2, 2, 6), 'f'), np.array([[-1, 5]], 'f'),
             np.ones((1, 2), bool), np.array([[True, False]]))
    frame[4][..., 3] = [-1, 1]
    kernel = pgs_island_step.build(bodies=3, rows=2, iterations=2)
    result = run(kernel, frame, 2)
    exact(result.delta, [[[1, -2], [-1, -.5]]])
    exact(result.impulse, [[0, -2.5]])
    exact(result.cvel[..., 3], [[0, 2.5, -2.5]])
    reverse = run(kernel, (*frame[:3], *(array[:, ::-1] for array in frame[3:])), 2)
    exact(reverse.delta[:, 0], [[-2.5, 0]])
