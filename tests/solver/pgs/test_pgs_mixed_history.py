"""Scalar reconstruction of mixed-row warm starts and complete PGS sweeps, then the kernel against the reference.

The kernel cases exercise identical runtime ports in NKI and compiled trn2 simulation.
"""

from pathlib import Path
from tempfile import mkdtemp
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.solver.pgs.pgs_mixed_history.reference import pgs_mixed_history
from neuron_sim.types import ConstraintType
from neuron_sim.solver.pgs.pgs_mixed_history.reference import MixedHistory, MixedStep
from neuron_sim.solver.pgs.pgs_mixed_history.reference import pgs_mixed_history as reference
from tests.support.chip_probe import resources

EQ = ConstraintType.EQUALITY
LIMIT = ConstraintType.LIMIT_JOINT
DOF = ConstraintType.FRICTION_DOF
TENDON = ConstraintType.FRICTION_TENDON
STOP = ConstraintType.LIMIT_TENDON


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _replay(args, iterations, history):
    free, inverse, jac, target, kind, owner, axis, active, loss, dt = args
    count = len(kind)
    source = np.full(count, -1, dtype=np.intp)
    impulse = np.zeros(count)
    response = np.zeros(count)
    pool = {}
    if history is not None:
        for slot in np.flatnonzero(history.valid):
            key = (history.efc_type[slot], history.efc_id[slot], history.direction[slot])
            pool.setdefault(key, slot)

    def project(row, value):
        if kind[row] == EQ:
            return value
        if kind[row] in (LIMIT, STOP):
            return max(0., value)
        bound = loss[row] * dt
        return min(bound, max(-bound, value))

    for row in np.flatnonzero(active):
        response[row] = jac[row] @ inverse @ jac[row]
        if response[row] <= 0:
            continue
        old = pool.pop((kind[row], owner[row], axis[row]), -1)
        source[row] = old
        if old >= 0:
            force = float(history.impulse[old]) / float(history.timestep)
            impulse[row] = project(row, force * dt)

    rows = np.flatnonzero(response > 0)

    def velocity():
        return free + inverse @ (jac[rows].T @ impulse[rows])

    forces = [impulse.copy()]
    speeds = [velocity()]
    for _ in range(iterations):
        for row in rows:
            error = target[row] - sum(coef * vel for coef, vel in zip(jac[row], velocity(), strict=True))
            impulse[row] = project(row, impulse[row] + error / response[row])
        forces.append(impulse.copy())
        speeds.append(velocity())
    return source, response > 0, np.array(forces), np.array(speeds)


def _reference_check(args, iterations, history=None):
    dtype = args[0].dtype
    result = pgs_mixed_history(*args, iterations, history)
    reference = []
    for env in range(len(args[0])):
        old = None if history is None else MixedHistory(*(field[env] for field in history))
        sample = [field[env].astype(np.float64) if field.dtype == dtype else field[env] for field in args]
        reference.append(_replay(sample, iterations, old))
    source, live, impulses, speeds = map(np.stack, zip(*reference, strict=True))
    np.testing.assert_array_equal(result.source, source, strict=True)
    np.testing.assert_array_equal(result.history.valid, live, strict=True)
    for key, field in zip(result.history[:3], args[4:7], strict=True):
        np.testing.assert_array_equal(key, np.where(live, field, 0), strict=True)
    np.testing.assert_array_equal(result.history.impulse, result.impulse, strict=True)
    np.testing.assert_array_equal(result.history.timestep, args[-1], strict=True)
    fixed = ~args[1].any(axis=2)
    for actual, expected in ((result.seed_impulse, impulses[:, 0]), (result.seed_qvel, speeds[:, 0]),
                             (result.round_impulse, impulses[:, 1:]), (result.round_qvel, speeds[:, 1:]),
                             (result.impulse, impulses[:, -1]), (result.qvel, speeds[:, -1])):
        assert actual.dtype == dtype and actual.shape == expected.shape
        ratio = np.abs(actual.astype(np.float64) - expected) / (16 * np.finfo(dtype).eps * (1 + np.abs(expected)))
        assert ratio.max(initial=0) <= 1
    for values in (result.seed_impulse, result.impulse, *result.round_impulse.swapaxes(0, 1)):
        np.testing.assert_array_equal(values[~live], 0)
    for values in (result.seed_qvel, result.qvel, *result.round_qvel.swapaxes(0, 1)):
        assert values[fixed].tobytes() == args[0][fixed].tobytes()
    return result


def _frame(dtype, nenv, index):
    rng = np.random.default_rng(720 + index)
    kinds = np.array([EQ, LIMIT, DOF, TENDON, EQ, LIMIT, EQ, DOF])
    owners = np.array([4, 4, 4, 4, 4, 7, 8, 9])
    directions = np.array([0, 1, 0, 0, 1, -1, 0, 0])
    slots = ([0, 1, 2, 3, 4, 5, 6], [4, 2, 5, 0, 3, 7], [7, 1, 4, 0, 2, 6, 3, 5])[index]
    if index == 1:
        directions[5] = 1
    order = np.stack([rng.permutation(slots) for _ in range(nenv)])
    shape = order.shape
    active = rng.random(shape) > .15
    active[-1] = True
    if nenv > 1:
        active[0] = False
    jac = rng.uniform(-1, 1, (*shape, 4)).astype(dtype)
    jac[..., 0] += np.where(jac[..., 0] < 0, -.5, .5)
    jac[~active] = np.nan
    target = rng.uniform(-.6, .6, shape).astype(dtype)
    target[~active] = np.nan
    free = rng.uniform(-.5, .5, (nenv, 4)).astype(dtype)
    free[:, -1] = -0.
    inverse = np.broadcast_to(np.array([[1, .25, 0, 0], [.25, 1, -.125, 0],
                                        [0, -.125, .75, 0], [0, 0, 0, 0]], dtype), (nenv, 4, 4)).copy()
    if nenv > 1:
        inverse[1] = 0
    loss = rng.uniform(0, 3, shape).astype(dtype)
    dt = rng.uniform(.02, .12, nenv).astype(dtype)
    return free, inverse, jac, target, kinds[order], owners[order], directions[order], active, loss, dt


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('iterations', [1, 2, 5])
def test_reference_three_frames(dtype, nenv, iterations):
    history = None
    for index in range(3):
        args = _frame(dtype, nenv, index)
        for field in (*args, *(history or ())):
            field.flags.writeable = False
        result = _reference_check(args, iterations, history)
        if index == 0:
            np.testing.assert_array_equal(result.seed_impulse, 0)
            np.testing.assert_array_equal(result.seed_qvel, args[0])
        else:
            assert np.any(result.seed_impulse[-1] != 0)
        history = result.history


def _simple(dtype, kinds):
    count = len(kinds)
    return (np.zeros((1, 2), dtype), np.eye(2, dtype=dtype)[None], np.ones((1, count, 2), dtype),
            np.zeros((1, count), dtype), np.array([kinds], int), np.zeros((1, count), int),
            np.zeros((1, count), int), np.ones((1, count), bool), np.ones((1, count), dtype), np.array([.5], dtype))


@pytest.mark.parametrize('iterations', [0, 1, 3])
def test_legalize_before_scatter(dtype, iterations):
    args = _simple(dtype, [EQ, LIMIT, TENDON, DOF, LIMIT, EQ])
    args[6][0, 4:] = [-1, 1]
    args[8][0, 2:4] = [3, 2]
    old = MixedHistory(*args[4:8], np.array([[-1, -3, 6, -4, 2, .25]], dtype), np.array([.25], dtype))
    result = _reference_check(args, iterations, old)
    np.testing.assert_array_equal(result.seed_impulse, [[-2, 0, 1.5, -1, 4, .5]])
    np.testing.assert_array_equal(result.seed_qvel, [[3, 3]])
    if iterations:
        np.testing.assert_array_equal(result.round_impulse[0, 0], [-5, 0, 1.5, -1, 4, .5])


@pytest.mark.parametrize('empty', [False, True])
def test_retire_and_switch_side(dtype, empty):
    args = _simple(dtype, [EQ, LIMIT])
    args[2][0] = np.eye(2)
    args[3][0] = [-3, 4]
    args[6][0, 1] = 1
    first = _reference_check(args, 1)
    np.testing.assert_array_equal(first.impulse, [[-3, 4]])
    middle = _simple(dtype, [] if empty else [EQ, LIMIT])
    if not empty:
        middle[7][0, 0] = False
        middle[6][0, 1] = -1
        middle[2][0, 1] = [0, -1]
        middle[3][0, 1] = 2
    second = _reference_check(middle, 2, first.history)
    np.testing.assert_array_equal(second.source, -1)
    np.testing.assert_array_equal(second.seed_impulse, 0)
    third = _reference_check(args, 0, second.history)
    np.testing.assert_array_equal(third.source, -1)
    np.testing.assert_array_equal(third.impulse, 0)


def test_reference_shared_velocity(dtype):
    args = _simple(dtype, [LIMIT, DOF, EQ])
    args[2][0] = [[1, 0], [1, 1], [0, 1]]
    args[3][0] = [2, 0, -1]
    result = _reference_check(args, 2)
    np.testing.assert_array_equal(result.round_impulse[0], [[2, -.5, -.5], [2.5, -.5, -.5]])
    np.testing.assert_array_equal(result.round_qvel[0], [[1.5, -1], [2, -1]])


def test_reorder_and_zero_cap(dtype):
    args = _simple(dtype, [EQ, DOF, EQ, EQ, TENDON, LIMIT])
    args[5][0, 2] = 1
    args[6][0, 3] = 1
    args[8][0, 1] = 0
    old = MixedHistory(np.array([[EQ, EQ, DOF, EQ, TENDON]]), np.array([[1, 0, 0, 0, 0]]),
                       np.array([[0, 1, 0, 0, 0]]), np.ones((1, 5), bool),
                       np.array([[2, -3, 4, 1, -.25]], dtype), args[-1])
    result = _reference_check(args, 0, old)
    np.testing.assert_array_equal(result.source, [[3, 2, 0, 1, 4, -1]])
    np.testing.assert_array_equal(result.impulse, [[1, 0, 2, -3, -.25, 0]])
    np.testing.assert_array_equal(result.qvel, [[-.25, -.25]])


def test_reference_first_responding_claim(dtype):
    args = _simple(dtype, [EQ, EQ, EQ, EQ])
    args[1][0, 1, 1] = 0
    args[0][0, 1] = 3
    args[2][0, 0] = [0, 1]
    args[5][0, 3] = 7
    old = MixedHistory(*args[4:7], np.array([[False, True, True, False]]),
                       np.array([[np.nan, 2, 5, 8]], dtype), args[-1])
    result = _reference_check(args, 1, old)
    np.testing.assert_array_equal(result.source, [[-1, 1, -1, -1]])
    np.testing.assert_array_equal(result.seed_qvel, [[2, 3]])
    np.testing.assert_array_equal(result.impulse, [[0, -3, 0, 0]])


def _tendon_limits(dtype):
    """Two tendon limit rows: a seed below zero, a target pulling below zero, both held at zero or above."""
    args = _simple(dtype, [STOP, STOP])
    args[2][0] = np.eye(2)
    args[3][0] = [-3, 4]
    args[6][0] = [1, -1]
    old = MixedHistory(*args[4:8], np.array([[-1, 2]], dtype), np.array([.25], dtype))
    return args, old


@pytest.mark.parametrize('iterations', [0, 1, 2])
def test_reference_tendon_limit(dtype, iterations):
    args, old = _tendon_limits(dtype)
    result = _reference_check(args, iterations, old)
    np.testing.assert_array_equal(result.source, [[0, 1]])
    np.testing.assert_array_equal(result.seed_impulse, [[0, 4]])
    np.testing.assert_array_equal(result.seed_qvel, [[0, 4]])
    np.testing.assert_array_equal(result.impulse, [[0, 4]])
    np.testing.assert_array_equal(result.qvel, [[0, 4]])
    np.testing.assert_array_equal(result.history.efc_type, [[STOP, STOP]])


def _kernel_check(actual, expected, fixed):
    from neuron_sim.solver.pgs.pgs_mixed_history import kernel as pgs_mixed_history

    worst = 0.
    for name, value, target in zip(pgs_mixed_history.BINDING.writes, (*actual[:-1], *actual.history),
                                   (*expected[:-1], *expected.history), strict=True):
        assert value.shape == target.shape, name
        if target.dtype != np.float32 or name == 'history_timestep':
            np.testing.assert_array_equal(value, target, err_msg=name)
            continue
        assert value.dtype == np.float32
        target = target.astype(np.float64)
        fraction = np.abs(value - target) / (16 * np.finfo(np.float32).eps * (1 + np.abs(target)))
        assert fraction.max(initial=0.) <= 1, (name, fraction.max())
        worst = max(worst, fraction.max(initial=0.))
    np.testing.assert_array_equal(actual.history.impulse, actual.impulse)
    for value in (actual.seed_impulse, actual.impulse, *actual.round_impulse.swapaxes(0, 1)):
        np.testing.assert_array_equal(value[~expected.history.valid].view(np.uint32), 0)
    for value in (actual.seed_qvel, actual.qvel, *actual.round_qvel.swapaxes(0, 1)):
        assert value[fixed].tobytes() == expected.seed_qvel[fixed].tobytes()


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, tmp_path, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    if request.param == 'trn2':
        from nki import _config

        from tests.support.compiled import namespace

        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        compile_trn2 = namespace()['compile_trn2']

    def launch(kernel, args, iterations, history=None):
        nenv, nv = args[0].shape
        rows = args[2].shape[1]
        ports = dict(zip(kernel.reads[:10], args, strict=True))
        if history is not None:
            ports.update(zip(kernel.reads[10:], history, strict=True))
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        batches = []
        for batch in kernel.batches(SimpleNamespace(nenv=nenv, **ports)):
            if request.param == 'nki':
                with _testing.simulator_only():
                    results = kernel.simulate_batch(*batch)
            else:
                folder = mkdtemp(dir=tmp_path)
                with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                    neff, results = compile_trn2(kernel.function, *batch, artifacts_dir=folder, simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
                report = resources(Path(folder))
                assert 0 < report['sbuf_bytes_per_partition'] <= kernel.sbuf_peak
            batches.append(results)
        assert len(batches) == (nenv + 127) // 128
        arrays = dict(zip(kernel.output_names, zip(*batches, strict=True), strict=True))
        row = (rows,)
        shapes = (row, row, (nv,), (iterations, rows), (iterations, nv), row, (nv,), *[row] * 5, ())
        fields = []
        for index, (name, shape) in enumerate(zip(kernel.writes, shapes, strict=True)):
            dtype = np.int32 if index in (0, 7, 8, 9, 10) else np.float32
            if 0 in shape:
                assert name not in arrays
                value = np.empty((nenv, *shape), dtype)
            else:
                value = np.concatenate(arrays[name])[:nenv].reshape(nenv, *shape)
                assert value.dtype == dtype
            fields.append(value)
        assert np.isin(fields[10], [0, 1]).all()
        fields[10] = fields[10].astype(bool)
        actual = MixedStep(*fields[:7], MixedHistory(*fields[7:]))
        expected = reference(*args, iterations, history)
        _kernel_check(actual, expected, ~args[1].any(axis=2))
        return actual

    return launch


@pytest.mark.simulator
@pytest.mark.parametrize('iterations', [0, 2])
def test_legalize(run, iterations):
    from neuron_sim.solver.pgs.pgs_mixed_history import kernel as pgs_mixed_history

    args = _simple(np.float32, [EQ, LIMIT, TENDON, DOF, LIMIT, EQ])
    args[6][0, 4:] = [-1, 1]
    args[8][0, 2:4] = [3, 2]
    old = MixedHistory(*args[4:8], np.array([[-1, -3, 6, -4, 2, .25]], np.float32), np.array([.25], np.float32))
    kernel = pgs_mixed_history.build(rows=6, nv=2, iterations=iterations)
    result = run(kernel, args, iterations, old)
    np.testing.assert_array_equal(result.seed_impulse, [[-2, 0, 1.5, -1, 4, .5]])
    np.testing.assert_array_equal(result.seed_qvel, [[3, 3]])


@pytest.mark.simulator
def test_kernel_tendon_limit(run):
    from neuron_sim.solver.pgs.pgs_mixed_history import kernel as pgs_mixed_history

    args, old = _tendon_limits(np.float32)
    kernel = pgs_mixed_history.build(rows=2, nv=2, iterations=1)
    result = run(kernel, args, 1, old)
    np.testing.assert_array_equal(result.seed_impulse, [[0, 4]])
    np.testing.assert_array_equal(result.impulse, [[0, 4]])
    np.testing.assert_array_equal(result.qvel, [[0, 4]])


@pytest.mark.simulator
def test_kernel_shared_velocity(run):
    from neuron_sim.solver.pgs.pgs_mixed_history import kernel as pgs_mixed_history

    args = _simple(np.float32, [LIMIT, DOF, EQ])
    args[2][0] = [[1, 0], [1, 1], [0, 1]]
    args[3][0] = [2, 0, -1]
    kernel = pgs_mixed_history.build(rows=3, nv=2, iterations=2, nold=0)
    result = run(kernel, args, 2)
    np.testing.assert_array_equal(result.round_impulse[0], [[2, -.5, -.5], [2.5, -.5, -.5]])
    np.testing.assert_array_equal(result.round_qvel[0], [[1.5, -1], [2, -1]])


@pytest.mark.simulator
def test_kernel_first_responding_claim(run):
    from neuron_sim.solver.pgs.pgs_mixed_history import kernel as pgs_mixed_history

    args = _simple(np.float32, [EQ] * 5)
    args[1][0, 1, 1] = 0
    args[0][0, 1] = -0.
    args[2][0, 0] = [0, 1]
    args[5][0] = [2**25, 2**25, 2**25, 2**25 + 1, 2**25 + 2]
    old = MixedHistory(*(field[:, :4] for field in args[4:7]), np.array([[False, True, True, True]]),
                       np.array([[np.nan, 2, 5, 8]], np.float32), args[-1])
    kernel = pgs_mixed_history.build(rows=5, nv=2, nold=4, iterations=1)
    result = run(kernel, args, 1, old)
    np.testing.assert_array_equal(result.source, [[-1, 1, -1, 3, -1]])
    np.testing.assert_array_equal(result.seed_qvel, [[10, -0.]])


@pytest.mark.simulator
def test_kernel_three_frames(run):
    from neuron_sim.solver.pgs.pgs_mixed_history import kernel as pgs_mixed_history

    kernel = pgs_mixed_history.build(rows=4, nv=2, iterations=2)
    args = _simple(np.float32, [EQ, LIMIT, DOF, TENDON])
    args[2][0] = [[1, 0], [0, 1], [1, 1], [1, -1]]
    args[3][0] = [-2, 3, 2, 4]
    args[6][0, 1] = 1
    old = MixedHistory(*args[4:7], np.zeros((1, 4), bool), np.full((1, 4), np.nan, np.float32), args[-1])
    first = run(kernel, args, 2, old)
    middle = tuple(field[:, [2, 0, 3, 1]].copy() if 2 <= index <= 8 else field.copy()
                   for index, field in enumerate(args))
    middle[7][0, 1] = False
    middle[6][0, 3] = -1
    middle[2][0, 3] *= -1
    middle[8][0, 0] = 0
    middle[9][:] = .25
    second = run(kernel, middle, 2, first.history)
    np.testing.assert_array_equal(second.source, [[2, -1, 3, -1]])
    third = run(kernel, args, 2, second.history)
    np.testing.assert_array_equal(third.source, [[-1, -1, 0, 2]])


@pytest.mark.simulator
def test_empty_replaces_history(run):
    from neuron_sim.solver.pgs.pgs_mixed_history import kernel as pgs_mixed_history

    args = _simple(np.float32, [EQ, LIMIT])
    old = MixedHistory(*args[4:8], np.array([[3, 4]], np.float32), args[-1])
    empty = _simple(np.float32, [])
    empty[0][0] = [-0., 3.5]
    kernel = pgs_mixed_history.build(rows=0, nold=2, nv=2, iterations=3)
    cleared = run(kernel, empty, 3, old)
    kernel = pgs_mixed_history.build(rows=2, nold=0, nv=2, iterations=0)
    result = run(kernel, args, 0, cleared.history)
    np.testing.assert_array_equal(result.source, -1)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [7, 129])
def test_dynamic_batch(run, nenv):
    from neuron_sim.solver.pgs.pgs_mixed_history import kernel as pgs_mixed_history

    args = _frame(np.float32, nenv, 1)
    previous = _frame(np.float32, nenv, 0)
    old = MixedHistory(*previous[4:8], previous[3], previous[-1])
    kernel = pgs_mixed_history.build(rows=6, nold=7, nv=4, iterations=2)
    result = run(kernel, args, 2, old)
    assert (result.source[-1] >= 0).any()
    assert (result.source[0] == -1).all()
