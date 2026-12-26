"""Closed forms for two drums sharing one cable.

The kernel cases replay runtime cable budgets on one program per topology and sweep count.
"""

import subprocess
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.cable.supports.cable_dual_reel import static as schema
from neuron_sim.cable.supports.cable_dual_reel import reference as reel
from neuron_sim.cable.supports.cable_dual_reel import reference as numpy_ref
from tests.support import compiled
from tests.support.chip_probe import resources


def xyz(values, dtype):
    return np.asarray(values, dtype=dtype)[..., None] * np.array([1, 0, 0], dtype=dtype)


def chain(dtype, points=(0, 4, 8), span=4, count=1):
    position = np.repeat(xyz(points, dtype)[None], count, axis=0)
    return schema.State(position, np.zeros_like(position), np.full(count, 10, dtype),
                        np.full(count, span, dtype), np.zeros(count, bool))


def step(state, request, travel=10, **overrides):
    data = dict(inv_mass=1, segment_weight=1, capacity=6, request=request, travel=travel,
                endpoint_position=state.position[:, [0, -1]], endpoint_velocity=0,
                external_force=0, dt=0.5, iterations=2)
    return reel.run(state, **(data | overrides))


def check(actual, expected):
    reference = np.asarray(expected, dtype=np.float64)
    bound = 16 * np.finfo(actual.dtype).eps * (1 + np.abs(reference))
    ratio = np.abs(actual.astype(np.float64) - reference) / bound
    assert np.all(ratio <= 1), ratio.max()
    return ratio.max()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize(('request_pair', 'travel', 'actual'), [
    ((2, -2), 3, (2, -2)),
    ((-2, 2), 3, (-2, 2)),
    ((3, 1), 4, (1.5, 0.5)),
    ((-2, -6), 6, (-1, -3)),
    ((4, -1), 5, (3, -1)),
    ((1, -7), 8, (1, -5)),
    ((5, 1), (0.5, 3), (0.5, 1)),
    ((-5, 5), (1, 2), (-1, 2)),
    ((5, 5), (1, 3), (0.5, 1.5)),
    ((1, -2), (0, 0), (0, 0)),
], ids=['exchange', 'reverse-exchange', 'shared-payout', 'shared-takeup', 'feed-credit',
        'draw-credit', 'single-stop', 'both-stop', 'local-before-shared', 'stalled'])
def test_loaded(dtype, request_pair, travel, actual):
    state = chain(dtype)
    result = step(state, request_pair, travel)
    span = 4 + sum(actual)
    gap = 8 - span
    tension = np.array([[6 * gap, 8 * gap]])
    assert reel.BINDING is schema.BINDING
    assert reel.BINDING.writes == result.state._fields + result._fields[1:]
    for value in (*result.state[:-1], *result[1:]):
        assert value.dtype == (bool if value is result.no_response else dtype)
    np.testing.assert_array_equal(result.actual_change, [actual])
    np.testing.assert_array_equal(result.interval, [[10 - actual[0], 14 + actual[1]]])
    np.testing.assert_array_equal(result.state.deployed, [span])
    np.testing.assert_array_equal(result.remaining, [6 - span])
    np.testing.assert_array_equal(result.reference_length, [[span / 2] * 2])
    np.testing.assert_array_equal(result.tension, tension)
    np.testing.assert_array_equal(result.work, -tension * actual)
    np.testing.assert_array_equal(result.reaction, xyz([[-6 * gap, 0, 8 * gap]], dtype))
    np.testing.assert_array_equal(result.state.position, xyz([[0, 8 - span / 2, 8]], dtype))
    np.testing.assert_array_equal(result.state.velocity, xyz([[0, gap, 0]], dtype))
    assert not result.no_response.any() and not result.support_work.any()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize(('rounds', 'points', 'tension'), [
    (0, [0, 3, 5, 10], [0, 0, 0]),
    (1, [0, 3, 8, 10], [1, 1, 4]),
    (2, [0, 4.5, 8, 10], [2, 3.5, 6.5]),
])
def test_reference_moving_supports(dtype, rounds, points, tension):
    state = chain(dtype, (-3, 2, 4, 15))
    state.velocity[0, 1, 0] = 1
    result = step(state, (2, -1), segment_weight=[2, 1, 2], dt=1, iterations=rounds,
                  endpoint_position=xyz([-1, 12], dtype), endpoint_velocity=xyz([1, -2], dtype),
                  external_force=xyz([2, 0, 1, -1], dtype))
    np.testing.assert_array_equal(result.reference_length, [[2, 1, 2]])
    np.testing.assert_array_equal(result.state.position, xyz([points], dtype))
    np.testing.assert_array_equal(result.state.velocity, xyz([[1, points[1] - 2, points[2] - 4, -2]], dtype))
    np.testing.assert_array_equal(result.tension, [tension])
    left, right = -2 - tension[0], 1 + tension[-1]
    np.testing.assert_array_equal(result.reaction, xyz([[left, 0, 0, right]], dtype))
    np.testing.assert_array_equal(result.support_work, [[left, -2 * right]])
    np.testing.assert_array_equal(result.work, [[-2 * tension[0], tension[-1]]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_exchange_ends(dtype):
    state = chain(dtype, (0, 3, 5, 7, 10), count=2)
    state.position[0, 1:4, 1:] = [[1, 2], [2, 0], [0, 1]]
    state.position[1] = state.position[0, ::-1]
    state.origin[1] = 14
    state.reverse[1] = True
    saved = [array.copy() for array in state]

    def pair(values):
        return np.array([values, values[::-1]], dtype=dtype)

    result = step(state, pair([4, 1]), pair([2, 3]), segment_weight=pair([3, 1, 0, 2]),
                  inv_mass=pair([0, 1, 2, 3, 0]), endpoint_velocity=xyz(pair([1, -2]), dtype), iterations=5)
    for value, original in zip(state, saved, strict=True):
        np.testing.assert_array_equal(value, original)
    for value in (result.state.position, result.state.velocity, result.interval, *result[3:]):
        np.testing.assert_array_equal(value[0], value[1, ::-1])
    np.testing.assert_array_equal(result.state.reverse, [False, True])
    np.testing.assert_array_equal(result.reference_length[0], [3, 1, 0, 2])
    assert np.all(result.tension > 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_reversals(dtype):
    state = chain(dtype, (0, 0, 0), span=0)
    for command, actual, interval in [
        ((-2, -2), (0, 0), (10, 10)), ((3, 3), (3, 3), (7, 13)),
        ((1, 3), (0, 0), (7, 13)), ((-2, 2), (-2, 2), (9, 15)),
        ((4, -4), (4, -4), (5, 11)), ((-5, -5), (-3, -3), (8, 8)),
        ((-1, 3), (-1, 3), (9, 11)),
    ]:
        result = step(state, command, segment_weight=[0, 1])
        state = result.state
        np.testing.assert_array_equal(result.actual_change, [actual])
        np.testing.assert_array_equal(result.interval, [interval])
        np.testing.assert_array_equal(result.reference_length, [[0, interval[1] - interval[0]]])
        np.testing.assert_array_equal(result.reference_length.sum(axis=1) + result.remaining, [6])
        for value in (state.position, state.velocity, result.tension, result.work, result.reaction):
            np.testing.assert_array_equal(value, 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_fixed_edge(dtype):
    result = step(chain(dtype, (0, 10)), (-3, 1), external_force=xyz([2, 3], dtype))
    np.testing.assert_array_equal(result.no_response, [[True]])
    np.testing.assert_array_equal(result.reference_length, [[2]])
    np.testing.assert_array_equal(result.tension, [[0]])
    np.testing.assert_array_equal(result.work, [[0, 0]])
    np.testing.assert_array_equal(result.reaction, xyz([[-2, -3]], dtype))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_loaded_reversals(dtype):
    state = chain(dtype)
    for command, interval, middle, speed, tension in [
        ((1, -1), (9, 13), 6, 4, (24, 32)),
        ((-1, 1), (10, 14), 6, 0, (40, 32)),
        ((2, -1), (8, 13), 5.5, -1, (26, 24)),
        ((-2, 1), (10, 14), 6, 1, (28, 32)),
    ]:
        result = step(state, command)
        state = result.state
        np.testing.assert_array_equal(result.interval, [interval])
        np.testing.assert_array_equal(state.position, xyz([[0, middle, 8]], dtype))
        np.testing.assert_array_equal(state.velocity, xyz([[0, speed, 0]], dtype))
        np.testing.assert_array_equal(result.tension, [tension])
        np.testing.assert_array_equal(result.work, -np.array([tension]) * command)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_zero_limit_and_slack(dtype):
    state = chain(dtype, (0, 0, 0))
    state.position[0, 1] = [0, 3, 4]
    result = step(state, (-1, 1), segment_weight=[0, 1], inv_mass=2)
    np.testing.assert_array_equal(result.state.position, 0)
    np.testing.assert_array_equal(result.state.velocity[0, 1], [0, -6, -8])
    np.testing.assert_array_equal(result.tension, [[10, 0]])
    np.testing.assert_array_equal(result.work, [[10, 0]])
    np.testing.assert_array_equal(result.reaction[0, 0], [0, -6, -8])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('count', [1, 7, 129])
def test_competition_batch(dtype, count):
    state = chain(dtype, count=count)
    rows = np.arange(count)
    state.reverse[:] = rows % 2 == 1
    state.deployed[:] = 2 + (rows % 11) / 10
    capacity = (state.deployed + 1 + (rows % 5) / 7).astype(dtype)
    requests = np.column_stack((2 + rows / 100, 3 - rows / 200)).astype(dtype)
    result = step(state, requests, capacity=capacity)
    limit = capacity.astype(np.float64)
    ratio = requests[:, 0].astype(np.float64) / requests[:, 1]
    right = (limit - state.deployed) / (1 + ratio)
    actual = np.column_stack((ratio * right, right))
    direction = np.where(state.reverse, -1, 1)
    start = 10 - direction * actual[:, 0]
    gap = 8 - limit
    loads = gap[:, None] * np.where(state.reverse[:, None], [8, 6], [6, 8])
    check(result.actual_change, actual)
    check(result.actual_change.sum(axis=1) + state.deployed, limit)
    check(result.interval, np.column_stack((start, start + direction * limit)))
    check(result.reference_length, limit[:, None] / 2)
    check(result.tension, loads)
    check(result.work, -loads * actual)
    check(result.state.position[:, 1, 0], 4 + direction * gap / 2)
    check(result.state.velocity[:, 1, 0], direction * gap)
    check(result.reaction[:, [0, -1], 0], loads * [-1, 1])
    np.testing.assert_array_equal(result.remaining, 0)
    np.testing.assert_array_equal(result.state.deployed, capacity)
    np.testing.assert_array_equal(result.state.position[:, [0, -1]], state.position[:, [0, -1]])
    np.testing.assert_array_equal(result.state.velocity[:, [0, -1]], 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('invalid', [dict(travel=-1), dict(capacity=3), dict(segment_weight=0),
                                     dict(inv_mass=-1), dict(dt=0), dict(endpoint_velocity=np.inf)])
def test_invalid(dtype, invalid):
    with pytest.raises(ValueError):
        step(chain(dtype), (0, 0), **invalid)


def _compiled(kernel, folder, ports):
    from nki import _config

    work = folder / 'sg00'
    if not work.exists():
        tools = compiled.namespace()
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
            neff, outputs = tools['compile_trn2'](kernel.function, *ports, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        log = (folder / 'log-neuron-cc.txt').read_text()
        assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
        stats = resources(folder)
        assert 0 < stats['sbuf_bytes_per_partition'] <= kernel.sbuf_peak
        return outputs
    program, = work.glob('bir_debug.*after-hbm_usage*.json')
    root = Path(find_spec('neuronxcc').origin).parent
    for name, port in zip(kernel.input_names, ports, strict=True):
        np.save(work / f'{name}.npy', port)
    files = [work / f'value_output_{index}-birsim.npy' for index in range(len(kernel.writes))]
    for path in files:
        path.unlink()
    command = [root / 'starfish/bin/walrus_driver', '-i', program, '--pass=bir_sim', '--enable-birsim=true',
               '--mem-mode=physical', '--enable-check-outputs=false', f'--program-dir={folder}',
               '--act-root-json', root / 'pwp/pwp_bin_trainium/act_info.json',
               '--dve-root-json', root / 'dve/dve_bin_gen3/dve_info.json']
    process = subprocess.run(command, cwd=work, check=True, capture_output=True, text=True, timeout=60)
    assert 'bir_sim_0 finished' in process.stdout + process.stderr
    return tuple(np.load(path) for path in files)


def _execute(kernel, folder, data):
    from neuron_sim.cable.supports.cable_dual_reel import kernel as reel
    from tests.support import kernel_contract_checks as _testing

    if folder is None:
        with _testing.simulator_only():
            return reel._result(kernel.simulate(data))
    batches = [_compiled(kernel, folder, ports) for ports in kernel.batches(data)]
    values = {}
    for name, parts in zip(kernel.writes, zip(*batches, strict=True), strict=True):
        target = getattr(data, name)
        tile = np.concatenate(parts)
        assert tile.dtype == (np.int32 if target.dtype == bool else np.float32)
        if target.dtype == bool:
            assert np.isin(tile, [0, 1]).all()
        values[name] = tile[:data.nenv].reshape(target.shape).astype(target.dtype, copy=False)
    return reel._result(data.replace(**values))


def _check(actual, expected, data):
    assert type(actual) is schema.CableDualReel and type(actual.state) is schema.State
    fixed = data.inv_mass == 0
    fixed[:, [0, -1]] = True
    quiet = expected.no_response.all(axis=1)
    exact = dict(position=fixed, velocity=fixed, reaction=~fixed | quiet[:, None], tension=expected.no_response,
                 work=expected.no_response[:, [0, -1]], support_work=quiet)
    worst = (0., '', 0, 0.)
    for name, got, want in zip(schema.BINDING.writes, (*actual.state, *actual[1:]),
                               (*expected.state, *expected[1:]), strict=True):
        assert got.shape == want.shape and got.dtype == want.dtype
        if want.dtype == bool:
            np.testing.assert_array_equal(got, want)
            continue
        assert got.dtype == np.float32 and np.isfinite(got).all() and np.isfinite(want).all()
        if name in exact:
            mask = exact[name]
            np.testing.assert_array_equal(got[mask].view(np.uint32), want[mask].view(np.uint32), err_msg=name)
        ref = want.astype(np.float64)
        error = abs(got - ref)
        ratio = error / (16 * np.finfo(np.float32).eps * (1 + abs(ref)))
        row = int(np.unravel_index(ratio.argmax(), ratio.shape)[0])
        worst = max(worst, (float(ratio.max()), name, row, float(error.max())))
        assert ratio.max() <= 1, (name, row, ratio.max(), got[row], want[row])
    np.testing.assert_array_equal(actual.state.deployed, expected.state.deployed)
    np.testing.assert_array_equal(actual.remaining, expected.remaining)
    assert (actual.tension >= 0).all()


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def solve(request, tmp_path_factory):
    from neuron_sim.cable.supports.cable_dual_reel import kernel as reel
    from neuron_sim.runtime import conv as _conv

    programs = {}

    def step(state, command, travel=10, *, reference=None, iterations=2, **changes):
        args = dict(inv_mass=1, segment_weight=1, capacity=6, request=command, travel=travel,
                    endpoint_position=state.position[:, [0, -1]], endpoint_velocity=0, external_force=0, dt=.5)
        args.update(changes)
        saved = [value.copy() for value in state]
        expected = numpy_ref.run(state if reference is None else reference, **args, iterations=iterations)
        spec = state.position.shape[1], iterations
        if spec not in programs:
            kernel = reel.build(*spec)
            assert reel.BINDING is schema.BINDING
            assert (kernel.reads, kernel.writes) == (schema.BINDING.reads, schema.BINDING.writes)
            assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
            folder = tmp_path_factory.mktemp(f'reel-{spec[0]}-{iterations}-') if request.param == 'trn2' else None
            programs[spec] = kernel, folder
        data = reel._pack(state, **args)
        actual = _execute(*programs[spec], data)
        for value, original in zip(state, saved, strict=True):
            np.testing.assert_array_equal(value, original)
        _check(actual, expected, data)
        return actual, expected

    return step


def _xyz(values):
    return np.asarray(values, np.float32)[..., None] * np.array([1, 0, 0], np.float32)


def _chain(count=1, points=(0, 4, 8)):
    position = np.repeat(_xyz(points)[None], count, axis=0)
    return schema.State(position, np.zeros_like(position), np.full(count, 10, np.float32),
                        np.full(count, 4, np.float32), np.zeros(count, bool))


@pytest.mark.parametrize('command,travel,change', [
    ((3, 1), 5, (1.5, .5)), ((-2, -6), 6, (-1, -3)), ((2, -2), 2, (2, -2)),
    ((-2, 2), 2, (-2, 2)), ((4, -1), 5, (3, -1)), ((1, -7), 8, (1, -5)),
    ((5, 5), (1, 3), (.5, 1.5)), ((-5, 5), (1, 2), (-1, 2)), ((1, -2), 0, (0, 0)),
    ((3, 3), (0, 4), (0, 2)), ((-6, -1), (6, 0), (-4, 0)), ((0, 0), 5, (0, 0)),
])
def test_shared_budget(solve, command, travel, change):
    result, _ = solve(_chain(), command, travel)
    span = 4 + sum(change)
    tension = np.array([[6, 8]]) * (8 - span)
    np.testing.assert_array_equal(result.actual_change, [change])
    np.testing.assert_array_equal(result.interval, [[10 - change[0], 14 + change[1]]])
    np.testing.assert_array_equal(result.reference_length, [[span / 2, span / 2]])
    np.testing.assert_array_equal(result.tension, tension)
    np.testing.assert_array_equal(result.work, -tension * change)


@pytest.mark.parametrize('reverse', [False, True])
def test_release_and_reversal(solve, reverse):
    state = _chain()
    state.reverse[:] = reverse
    reference = state
    for command, change, span, start in [((3, 1), (1.5, .5), 6, 1.5), ((1, 1), (0, 0), 6, 1.5),
                                         ((-3, 1), (-3, 1), 4, -1.5), ((-4, -4), (-2, -2), 0, -3.5),
                                         ((1, 2), (1, 2), 3, -2.5)]:
        actual, expected = solve(state, command, reference=reference)
        state, reference = actual.state, expected.state
        np.testing.assert_array_equal(actual.actual_change, [change])
        np.testing.assert_array_equal(state.origin, [10 + (start if reverse else -start)])
        np.testing.assert_array_equal(state.deployed, [span])


@pytest.mark.parametrize('count', [1, 7, 129])
def test_competing_batch(solve, count):
    state = _chain(count)
    rows = np.arange(count)
    state.origin[:] += rows / 16
    state.reverse[:] = rows % 2 == 1
    state.deployed[:] = 2 + rows % 11 / 10
    capacity = (state.deployed + 1 + rows % 5 / 7).astype(np.float32)
    command = np.column_stack((2 + rows / 100, 3 - rows / 200)).astype(np.float32)
    first, expected = solve(state, command, capacity=capacity)
    np.testing.assert_array_equal(first.remaining, 0)
    second, _ = solve(first.state, -command, [1, .5], reference=expected.state, capacity=capacity,
                      segment_weight=[1, 3], endpoint_velocity=_xyz([.25, -.5]), external_force=_xyz([1, 2, -3]))
    np.testing.assert_array_equal(second.state.deployed, capacity - 1.5)


@pytest.mark.parametrize('iterations', [0, 1, 2])
def test_kernel_moving_supports(solve, iterations):
    state = _chain(points=(-3, 2, 4, 15))
    state.velocity[0, 1, 0] = 1
    actual, _ = solve(state, [2, -1], segment_weight=[2, 1, 2], dt=1, iterations=iterations,
                      endpoint_position=_xyz([-1, 12]), endpoint_velocity=_xyz([1, -2]),
                      external_force=_xyz([2, 0, 1, -1]))
    expected_work = [[-2, -2], [-3, -10], [-4, -15]][iterations]
    np.testing.assert_array_equal(actual.support_work, [expected_work])


def test_swap(solve):
    state = _chain(2, (0, 3, 7, 10))
    state.position[0, 1:3, 1:] = [[1, 2], [2, 0]]
    state.position[1] = state.position[0, ::-1]
    state.origin[1], state.reverse[1] = 14, True

    def pair(values):
        return np.array([values, values[::-1]], np.float32)

    result, _ = solve(state, pair([4, 1]), pair([2, 3]), segment_weight=pair([2, 0, 4]),
                      inv_mass=pair([1, 1, 2, 1]), endpoint_velocity=_xyz(pair([1, -2])))
    for field in (result.state.position, result.state.velocity, result.interval, *result[3:]):
        np.testing.assert_array_equal(field[0], field[1, ::-1])


def test_fixed_and_slack(solve):
    state = _chain(3, (0, 0, 0))
    state.position[:, 1] = [0, 3, 4]
    result, expected = solve(state, [-1, 1], segment_weight=[0, 1], inv_mass=[[1, 2, 1], [1, 0, 1], [0, 1, 0]],
                             external_force=[[1, 2, 3], [0, 0, 0], [-1, 3, 1]])
    np.testing.assert_array_equal(expected.tension, [[10, 0], [0, 0], [20, 0]])
    np.testing.assert_array_equal(result.tension[:, 1], 0)
    np.testing.assert_array_equal(result.no_response[:, 0], [False, True, False])


def test_single_segment(solve):
    state = _chain(2, (1, 9))
    state.reverse[1] = True
    result, _ = solve(state, [3, 1], endpoint_velocity=[[1, 2, -1], [-2, 3, 1]],
                      external_force=[[1, -1, 3], [2, 4, -2]])
    assert result.no_response.all()
    np.testing.assert_array_equal(result.work, 0)
    np.testing.assert_array_equal(result.support_work, [[2, -3], [2, -3]])
