"""Independent small-polytope checks for joint force limits.

Same runtime inputs through the NKI simulator and the lowered trn2 program.
"""

import subprocess
from importlib.util import find_spec
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.actuation.drives.drive_joint_limits import reference as drive_joint_limits
from neuron_sim.runtime import launcher
from neuron_sim.actuation.drives.drive_joint_limits import reference as numpy_ref
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources

SLOTS = [[3, 0, -1], [1, 2, 4], [-1, -1, -1]]


def _enumerate(goal, low, high, velocity, drive, regen):
    """Every subset's signed power must lie between -regen and drive.

    Enumerate affine projections onto all independent faces, including
    vertices and the unconstrained interior, then minimize distance.
    """
    size = len(goal)
    subsets = np.array(list(product((0, 1), repeat=size))[1:]) * velocity
    normals = np.vstack((np.eye(size), -np.eye(size), subsets, -subsets))
    bounds = np.r_[high, -low, np.full(len(subsets), drive), np.full(len(subsets), regen)]
    candidates = [goal]
    for count in range(1, size + 1):
        for face in combinations(range(len(bounds)), count):
            rows = normals[list(face)]
            if np.linalg.matrix_rank(rows) != count:
                continue
            offset = rows @ goal - bounds[list(face)]
            candidates.append(goal - rows.T @ np.linalg.solve(rows @ rows.T, offset))
    points = np.array(candidates)
    feasible = points[(points @ normals.T <= bounds + 16 * np.finfo(float).eps * (1 + abs(bounds))).all(axis=1)]
    if not len(feasible):
        return None
    return feasible[np.argmin(np.sum((feasible - goal)**2, axis=1))]


def _reference_check(moment, qvel, previous, target, dt, rise, fall, slots, drive, regen):
    inputs = tuple(map(np.asarray, (moment, qvel, previous, target, dt, rise, fall, slots, drive, regen)))
    before = [value.copy() for value in inputs]
    with np.errstate(all='raise'):
        result = drive_joint_limits.run(*inputs)
    for value, original in zip(inputs, before, strict=True):
        np.testing.assert_array_equal(value, original)
    dtype = previous.dtype
    moment, qvel, previous, target, dt, rise, fall, _, drive, regen = (value.astype(float) for value in inputs)
    low, high = previous - dt * fall, previous + dt * rise
    speed_terms = moment * qvel[:, None, :]
    velocity = speed_terms.sum(axis=2)
    shape = (len(qvel), len(slots))
    drive, regen = np.broadcast_to(drive, shape), np.broadcast_to(regen, shape)
    force = np.empty_like(previous)
    used, returned = np.zeros(shape), np.zeros(shape)
    for env, group in np.ndindex(shape):
        ids = [index for index in slots[group] if index != -1]
        if not ids:
            continue
        key = env, ids
        optimum = _enumerate(target[key], low[key], high[key], velocity[key], drive[env, group], regen[env, group])
        assert optimum is not None
        force[key] = optimum
        power = optimum * velocity[key]
        used[env, group] = sum(value for value in power if value > 0)
        returned[env, group] = -sum(value for value in power if value < 0)
    terms = moment * force[..., None]
    expected = (velocity, force, force, terms.sum(axis=1), force * velocity, used, returned)
    scales = [abs(value) for value in expected]
    scales[0] = abs(speed_terms).sum(axis=2)
    scales[3] = abs(terms).sum(axis=1)
    peak = 0.0
    for actual, reference, scale in zip(result, expected, scales, strict=True):
        assert actual.dtype == dtype and actual.shape == reference.shape
        ratio = abs(actual - reference) / (16 * np.finfo(dtype).eps * (scale + 1))
        assert np.all(ratio <= 1), (ratio.max(), actual, reference)
        peak = max(peak, ratio.max(initial=0))
    assert np.all(result.drive_used <= drive) and np.all(result.regen_used <= regen)
    assert np.all(result.actuator_force >= low) and np.all(result.actuator_force <= high)
    np.testing.assert_array_equal(result.history, result.actuator_force)
    assert not np.shares_memory(result.history, result.actuator_force)
    return result


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('previous,target,rise,fall,drive,regen', [
    ([0, 0], [1, -2], 5, 5, 10, 10),
    ([1, -2], [6, -7], 2, 1, 20, 20),
    ([0, 0], [4, -3], 8, 8, 5, 0),
    ([4, 0], [4, -5], 8, 1, 6, 0),
    ([4, 0], [4, -5], 8, 1, 3, 0),
    ([0, 0], [5, 4], 6, 6, 2, 3),
    ([0, 0], [-5, 4], 6, 6, 0, 0),
    ([-2, 1], [7, -6], [1, 0], [0, 4], 3, 2),
    ([0, 0], [8, -4], 2, 5, 6, 0),
])
def test_faces(dtype, previous, target, rise, fall, drive, regen):
    _reference_check(np.eye(2, dtype=dtype)[None], np.array([[1, -2]], dtype), np.array([previous], dtype),
                     np.array([target], dtype), 1, rise, fall, [[1, 0, -1]], drive, regen)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_widely_separated_breakpoints(dtype):
    result = drive_joint_limits.run(np.ones((1, 2, 1), dtype), np.ones((1, 1), dtype), np.zeros((1, 2), dtype),
                                    np.array([[1e20, 2]], dtype), 1, 4, 4, [[0, 1]], 5, 0)
    np.testing.assert_array_equal(result.actuator_force, [[4, 1]])
    np.testing.assert_array_equal(result.history, [[4, 1]])
    np.testing.assert_array_equal(result.qfrc_actuator, [[5]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_stationary_and_opposing(dtype):
    moment = np.array([[[1, 1], [-1, 1], [2, -1]]], dtype)
    result = _reference_check(moment, np.array([[1, 1]], dtype), np.zeros((1, 3), dtype),
                              np.array([[3, -5, -4]], dtype), 0.5, 10, 6, [[0, 1, 2]], 0, 1)
    np.testing.assert_array_equal(result.actuator_force, [[0, -3, -1]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_shared_floor_and_two_free_axes(dtype):
    moment = np.array([[[1], [-2], [1]]], dtype)
    result = _reference_check(moment, np.ones((1, 1), dtype), np.array([[4, 0, 0]], dtype),
                              np.array([[3, -4, 3]], dtype), 1, 5, [1, 5, 5], [[2, 0, 1]], 9, 0)
    np.testing.assert_array_equal(result.history, [[3, -2, 2]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_history_reversal(dtype):
    moment = np.array([[[1], [1]]], dtype)
    previous = np.zeros((1, 2), dtype)
    for speed, goal, drive, regen, expected in [(1, 4, 4, 10, 2), (-1, 6, 10, 6, 3), (1, -5, 10, 0, 1)]:
        result = _reference_check(moment, np.array([[speed]], dtype), previous, np.full_like(previous, goal),
                                  1, 4, 2, [[0, 1]], drive, regen)
        np.testing.assert_array_equal(result.history, [[expected, expected]])
        previous = result.history


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_batched_groups(dtype, nenv):
    rng = np.random.default_rng(97 + nenv)
    moment = rng.integers(-2, 3, (nenv, 4, 3)).astype(dtype) / 2
    qvel = rng.integers(-2, 3, (nenv, 3)).astype(dtype)
    previous = rng.integers(-3, 4, (nenv, 4)).astype(dtype) / 2
    target = rng.integers(-12, 13, previous.shape).astype(dtype) / 4
    budgets = rng.integers(0, 14, (2, nenv, 3)).astype(dtype) / 4
    _reference_check(moment, qvel, previous, target, 0.5, [3, 6, 4, 5], [4, 3, 5, 6],
                     [[3, 0], [-1, -1], [1, 2]], *budgets)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('speed,dt', [(1, 1), (-1, 1), (1, 0)])
def test_infeasible_rejects_batch(dtype, speed, dt):
    previous = np.array([[0, 0], [3, 4]], dtype)
    before = previous.copy()
    velocity = np.array([speed, speed], float)
    assert _enumerate(np.zeros(2), previous[1] - dt, previous[1] + dt, velocity, 4, 4) is None
    with pytest.raises(ValueError, match='infeasible'):
        drive_joint_limits.run(np.ones((2, 2, 1), dtype), np.full((2, 1), speed, dtype), previous,
                               np.zeros_like(previous), dt, 1, 1, [[0, 1]], 4, 4)
    np.testing.assert_array_equal(previous, before)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('change', [dict(dt=-1), dict(fall=np.nan), dict(rise=-1), dict(drive_budget=-1),
                                    dict(regen_budget=np.inf), dict(group_slots=[[0, 0]]), dict(group_slots=[[-1]]),
                                    dict(group_slots=[[0.0]]), dict(target=np.zeros((1, 2)))])
def test_invalid(dtype, change):
    args = dict(actuator_moment=np.ones((1, 1, 1), dtype), qvel=np.ones((1, 1), dtype),
                previous=np.zeros((1, 1), dtype), target=np.ones((1, 1), dtype), dt=1, rise=1, fall=1,
                group_slots=[[0]], drive_budget=1, regen_budget=1)
    with pytest.raises(ValueError):
        drive_joint_limits.run(**(args | change))


def _case(envs=1):
    from neuron_sim.actuation.drives.drive_joint_limits import kernel

    def batch(row):
        return np.repeat(np.array([row], np.float32), envs, axis=0)

    return kernel.bind(batch([[1, 0, 0], [-2, 0, 1], [0, 1, 0], [1, 1, 0], [0, 1, 1]]), batch([1, 1, 0]),
                       batch([0] * 5), batch([6, -4, 3, 4, -3]), 1, [4, 4, 5, 5, 3], [5, 6, 4, 5, 4], SLOTS,
                       batch([6, 7, 0]), batch([3, 1, 0]))


@pytest.fixture(scope='module')
def compiled(tmp_path_factory):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.actuation.drives.drive_joint_limits import kernel

    folder = tmp_path_factory.mktemp('limits')
    model, data = _case()
    program = kernel.build(model)
    compile_trn2 = compiled_support.namespace()['compile_trn2']
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, first = compile_trn2(program.function, *next(program.batches(data)), artifacts_dir=str(folder),
                                   simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    stats = resources(folder)
    assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    assert stats['instructions']['DMA'] == program.instructions['DMA']
    work = folder / 'sg00'
    graph, = work.glob('bir_debug.*after-hbm_usage*.json')
    package = Path(find_spec('neuronxcc').origin).parent
    driver = package / 'starfish/bin/walrus_driver'
    tables = package / 'pwp/pwp_bin_trainium/act_info.json'
    outputs = [work / f'value_output_{index}-birsim.npy' for index in range(len(program.writes))]

    def replay(batch):
        for name, value in zip(program.reads, batch, strict=True):
            np.save(work / f'{name}.npy', value)
        for output in outputs:
            output.unlink()
        subprocess.run([driver, '-i', graph, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}',
                        f'--act-root-json={tables}'], cwd=work, check=True)
        return tuple(np.load(output) for output in outputs)

    def unpack(bound, batches):
        fields = {}
        for name, parts in zip(program.writes, zip(*batches, strict=True), strict=True):
            host = getattr(bound, name)
            for part in parts:
                assert part.shape[:2] == (128, 1)
                assert part.dtype == (np.int32 if host.dtype == bool else np.float32)
                if host.dtype == bool:
                    assert ((part == 0) | (part == 1)).all()
            fields[name] = np.concatenate(parts)[:bound.nenv].reshape(host.shape).astype(host.dtype, copy=False)
        return bound.replace(**fields)

    _kernel_check(data, unpack(data, [first]))

    def execute(spec, bound):
        assert spec.sizes == model.sizes
        assert_array_equal(spec.group_slots, model.group_slots)
        return unpack(bound, [replay(batch) for batch in program.batches(bound)])

    return execute


def _simulate(model, data):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.actuation.drives.drive_joint_limits import kernel

    with _testing.simulator_only():
        result = launcher.run_segment(model, data, kernel.BINDING.segment, device='sim')
    assert launcher.last_run()['execution'] == 'simulator'
    return result


@pytest.fixture(params=['nki', 'trn2'])
def execute(request):
    launch = _simulate if request.param == 'nki' else request.getfixturevalue('compiled')

    def checked(model, data, failed=()):
        before = data.previous.copy()
        result = launch(model, data)
        assert_array_equal(data.previous, before)
        _kernel_check(data, result, failed)
        return result

    return checked


def _kernel_check(data, result, failed=()):
    from neuron_sim.actuation.drives.drive_joint_limits import kernel

    flags = np.zeros(data.nenv, bool)
    flags[list(failed)] = True
    assert_array_equal(result.infeasible, flags, strict=True)
    valid = data.valid
    previous = np.where(valid, data.previous, 0.)
    rise, fall = (np.where(valid, value, 0.) for value in (data.rise, data.fall))
    args = (data.actuator_moment, data.qvel, previous, data.target)
    if failed:
        with pytest.raises(ValueError, match='infeasible'):
            numpy_ref.run(*args, data.dt[0], rise, fall, SLOTS, data.drive_budget, data.regen_budget)
        rise[flags] = fall[flags] = 0
    drive, regen = (np.where(flags[:, None], np.finfo(np.float32).max, value)
                    for value in (data.drive_budget, data.regen_budget))
    expected = numpy_ref.run(*args, data.dt[0], rise, fall, SLOTS, drive, regen)
    expected.history[~valid] = data.previous[~valid]
    assert_array_equal(result.history[flags], data.previous[flags])
    assert_array_equal(result.history[valid], result.actuator_force[valid])
    assert_array_equal(result.history[~valid], data.previous[~valid])
    assert_array_equal(result.actuator_force[~valid], 0.)
    assert not np.shares_memory(result.history, result.actuator_force)
    lower = previous - data.dt[:, None] * fall
    upper = previous + data.dt[:, None] * rise
    assert np.all(result.actuator_force >= lower)
    assert np.all(result.actuator_force <= upper)
    fixed = lower == upper
    assert_array_equal(result.actuator_force[fixed], lower[fixed])
    assert np.all(result.drive_used[~flags] <= drive[~flags])
    assert np.all(result.regen_used[~flags] <= regen[~flags])
    peak = (0., 0., '', 0)
    for name, reference in zip(kernel.BINDING.writes[:-1], expected, strict=True):
        actual = getattr(result, name)
        assert actual.shape == reference.shape and actual.dtype == reference.dtype == np.float32
        scale = abs(reference.astype(float))
        if name == 'actuator_velocity':
            scale = abs(data.actuator_moment.astype(float) * data.qvel[:, None, :]).sum(axis=2)
        if name == 'qfrc_actuator':
            scale = abs(data.actuator_moment.astype(float) * expected.actuator_force[..., None]).sum(axis=1)
        delta = abs(actual.astype(float) - reference)
        ratio = delta / (16 * np.finfo(np.float32).eps * (1 + scale))
        assert np.all(ratio <= 1), (name, ratio.max(), actual, reference)
        peak = max(peak, (float(ratio.max()), float(delta.max()), name, int(ratio.argmax() // ratio.shape[1])))


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('envs', [1, 7, 129, 2048])
def test_groups(execute, envs):
    model, data = _case(envs)
    rng = np.random.default_rng(97 + envs)

    def sample(shape, low, high):
        return rng.integers(low, high, shape).astype(np.float32) / 4

    data = data.replace(actuator_moment=sample(data.actuator_moment.shape, -8, 9), qvel=sample(data.qvel.shape, -8, 9),
                        previous=sample(data.previous.shape, -8, 9), target=sample(data.target.shape, -32, 33),
                        drive_budget=sample(data.drive_budget.shape, 0, 48),
                        regen_budget=sample(data.regen_budget.shape, 0, 48))
    execute(model, data)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('case', ['dual', 'reverse', 'stationary', 'zero', 'floor', 'wide', 'unlimited'])
def test_projection(execute, case):
    model, data = _case()
    if case == 'reverse':
        data = data.replace(qvel=-data.qvel)
    elif case == 'stationary':
        data.qvel[:] = [1, -1, 1]
    elif case == 'zero':
        data = data.replace(drive_budget=np.zeros_like(data.drive_budget),
                            regen_budget=np.zeros_like(data.regen_budget))
    elif case == 'floor':
        data.previous[:] = [8, -6, 0, 0, 0]
        data = data.replace(drive_budget=np.array([[3, 4, 0]], np.float32))
    elif case == 'wide':
        data.target[0, 0] = 1e20
    elif case == 'unlimited':
        data = data.replace(drive_budget=np.full_like(data.drive_budget, 100),
                            regen_budget=np.full_like(data.regen_budget, 100))
    result = execute(model, data)
    if case == 'dual':
        assert_array_equal(result.drive_used, [[6, 7, 0]])
        assert_array_equal(result.regen_used, [[0, 1, 0]])


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('direction', [1, -1])
def test_infeasible_is_local(execute, direction):
    model, data = _case(7)
    data.previous[4, 0] = 15
    data.qvel[4] *= direction
    result = execute(model, data, (4,))
    assert_array_equal(result.actuator_force[4], data.previous[4])


@pytest.mark.simulator
@pytest.mark.compiled
def test_new_budget_and_history(execute):
    model, data = _case(7)
    first = execute(model, data)
    drive = data.drive_budget.copy()
    drive[-1, 0] = 1
    regen = data.regen_budget.copy()
    regen[-1, 1] = 0
    second = execute(model, data.replace(previous=first.history, drive_budget=drive, regen_budget=regen))
    assert second.drive_used[-1, 0] < first.drive_used[-1, 0]
    assert second.regen_used[-1, 1] < first.regen_used[-1, 1]
    assert_array_equal(second.drive_used[:-1], first.drive_used[:-1])
    reverse = data.replace(previous=second.history, target=-data.target, qvel=-data.qvel,
                           rise=np.ones_like(data.rise), fall=np.ones_like(data.fall))
    held = execute(model, reverse, tuple(range(data.nenv)))
    execute(model, reverse.replace(previous=held.history, regen_budget=np.full_like(regen, 10)))


@pytest.mark.simulator
@pytest.mark.compiled
def test_runtime_valid(execute):
    model, data = _case(7)
    data.previous[2, 3] = 1
    first = execute(model, data)
    valid = data.valid.copy()
    valid[2, 3] = False
    valid[5] = False
    second = execute(model, data.replace(valid=valid))
    assert first.actuator_force[2, 3] != second.actuator_force[2, 3]
    assert_array_equal(second.qfrc_actuator[5], 0.)


@pytest.mark.simulator
@pytest.mark.compiled
def test_fixed_interval(execute):
    model, data = _case(7)
    data.previous[:] = [1, -1, 1, 1, -1]
    held = execute(model, data.replace(dt=np.zeros_like(data.dt)))
    assert_array_equal(held.history, data.previous)
    tightened = data.drive_budget.copy()
    tightened[1, 1] = 2
    execute(model, held.replace(previous=held.history, drive_budget=tightened), (1,))
