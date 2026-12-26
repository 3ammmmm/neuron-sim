"""Closed-form contacts, sweep prefixes and independent nodal momentum budgets.

Execute both simulator levels against the float32 contract.
"""

import inspect
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal as exact

from neuron_sim.cable.supports.cable_slider_train import static
from neuron_sim.cable.supports.cable_slider_train import reference as train
from neuron_sim.cable.supports.cable_slider_train import reference as numpy_ref
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def line(dtype, knots=(0, 2, 4)):
    return np.array([[[knot, 0, 0] for knot in knots]], dtype=dtype)


def test_ports():
    assert static.STAGES == ()
    assert static.BINDING is train.BINDING
    assert static.BINDING.segment == 'cable_slider_train'
    assert static.BINDING.reads == tuple(inspect.signature(train.run).parameters)
    assert static.BINDING.writes == train.CableSliderTrain._fields


@pytest.mark.parametrize(('knots', 'segments', 'fraction', 'loads'), [
    ((0, 4), [0, 0], [0.375, 0.625], [0.375, -0.375]),
    ((0, 2, 4), [0, 1], [0.75, 0.25], [0.375, 0, -0.375]),
    ((0, 1.5, 1.5, 3.5, 4), [2, 2], [0, 0.5], [0, 0, 0.75, -0.75, 0]),
])
def test_free_pair(dtype, knots, segments, fraction, loads):
    nodes = line(dtype, knots)
    result = train.run(nodes, nodes * 0, [[61, 7]], [1, 3], [2, -1], [1, 3], 1, 1, 3)
    exact(result.arc_length, [[1.5, 2.5]])
    exact(result.relative_speed, [[0.5, -0.5]])
    exact(result.velocity, line(dtype, [0.5, -0.5]))
    exact(result.segment, [segments])
    exact(result.fraction, [fraction])
    exact(result.pair_impulse, [[1.5, 0]])
    exact(result.constraint_impulse, [[-1.5, 1.5]])
    exact(result.node_impulse, line(dtype, loads))
    exact(result.node_impulse.sum(axis=1), 0)
    exact(result.spacing_error, 0)
    exact(result.infeasible, False)


@pytest.mark.parametrize('rounds', [1, 2, 3, 5])
def test_forward_sweep_prefix(dtype, rounds):
    nodes = line(dtype, [0, 8])
    result = train.run(nodes, nodes * 0, [[8, -1, 12, 3]], [6, 0, 2, 4], [-4, 0, 4, 0], 1, 1, 0.5, rounds)
    tail = 4.0 ** -rounds
    exact(result.arc_length, [[5 - tail, 0, 3 + 2 * tail, 4 - tail]])
    exact(result.relative_speed, [[-2 - 2 * tail, 0, 2 + 4 * tail, -2 * tail]])
    exact(result.pair_impulse, [[0, 0, 2 - 4 * tail, 2 - 2 * tail]])
    exact(result.constraint_impulse, [[2 - 2 * tail, 0, -2 + 4 * tail, -2 * tail]])
    exact(result.spacing_error, [3 * tail])
    exact(result.infeasible, False)
    exact(result.active_count, [3])


def test_tie_identity_and_padding(dtype):
    nodes = line(dtype)
    ids = np.array([[9, -1, 2, -1]], np.int32)
    arc = np.array([[2, np.nan, 2, np.inf]], dtype)
    result = train.run(nodes, nodes * 0, ids, arc, 0, [1, 0, 1, np.nan], 1, 1, 1)
    exact(result.slider_id, ids, strict=True)
    exact(result.arc_length, [[2.5, 0, 1.5, 0]])
    exact(result.segment, [[1, -1, 0, -1]])
    exact(result.pair_impulse, [[0, 0, 0.5, 0]])
    exact(result.node_impulse, line(dtype, [0.125, 0, -0.125]))
    exact(arc, [[2, np.nan, 2, np.inf]])


@pytest.mark.parametrize('side', [-1, 1])
def test_pinned_slider(dtype, side):
    nodes = line(dtype)
    result = train.run(nodes, nodes * 0, [[7, 4]], [2, 2 + side], [99, -side], [1, 2], 1, 0.5, 2,
                       fixed=[True, False])
    exact(result.arc_length, [[2, 2 + side]])
    exact(result.relative_speed, 0)
    exact(result.constraint_impulse, [[0, 2 * side]])
    exact(result.pair_impulse, [[2, 0]] if side > 0 else [[0, 2]])
    exact(result.node_impulse, line(dtype, [0, -1, -1] if side > 0 else [1, 1, 0]))


def test_end_stops_and_fixed_nodes(dtype):
    nodes = line(dtype, [0, 0, 2, 4, 4])
    result = train.run(nodes, nodes + 2, [[4, 0]], [1, 3], [-3, 2], [2, 1], 1, 0.5, 3, node_fixed=True)
    exact(result.arc_length, [[0, 4]])
    exact(result.at_endpoint, True)
    exact(result.segment, [[1, 2]])
    exact(result.fraction, [[0, 1]])
    exact(result.velocity, 0)
    exact(result.constraint_impulse, [[6, -2]])
    exact(result.node_impulse, line(dtype, [0, -6, 0, 2, 0]))


def test_turn_and_shared_transport(dtype):
    nodes = np.array([[[0, 0, 0], [2, 0, 0], [2, 2, 0]]], dtype)
    motion = np.array([[[0, 0, 0], [0, 0, 2], [0, 0, 4]]], dtype)
    result = train.run(nodes, motion, [[3, 9]], [1, 3.5], [2, 0], [2, 1], 0.5, 1, 2,
                       external_force=[[0, 0, 0], [2, 0, 0]])
    exact(result.segment, [[1, 1]])
    exact(result.position, [[[2, 1, 0], [2, 1.5, 0]]])
    exact(result.velocity, [[[0, 2, 3], [0, 0, 3.5]]])
    exact(result.constraint_impulse, 0)
    exact(result.node_impulse, [[[0, 0, 0], [2.5, -2, -2], [3.5, -2, -2]]])


def test_collision_after_crossing_knot(dtype):
    nodes = np.array([[[0, 0, 0], [1, 0, 0], [1, 2, 0], [1, 4, 0]]], dtype)
    result = train.run(nodes, nodes * 0, [[8, 3]], [0.5, 3.5], [3, -0.5], 1, 1.5, 1, 1)
    exact(result.arc_length, [[2.5, 4]])
    exact(result.segment, [[1, 2]])
    exact(result.fraction, [[0.75, 0.5]])
    exact(result.constraint_impulse, [[-1, 1]])
    exact(result.velocity, [[[0, 2, 0], [0, 0.5, 0]]])
    exact(result.node_impulse, [[[0, 0, 0], [0.75, -0.5, 0], [2.25, -2, 0], [0, -0.5, 0]]])
    exact(result.node_impulse.sum(axis=1) + result.velocity.sum(axis=1), [[3, -0.5, 0]])


def test_forced_and_pinned(dtype):
    nodes = line(dtype)
    result = train.run(nodes, nodes * 0, [[0, 1]], [0.5, 3], 0, 2, 1, 0.5, 2,
                       fixed=[False, True], external_force=[[4, 2, 0], [-2, 0, 4]])
    exact(result.arc_length, [[1, 3]])
    exact(result.relative_speed, [[1, 0]])
    exact(result.constraint_impulse, [[0, 1]])
    exact(result.node_impulse, [[[0, 0.5, 0], [-0.5, 0.5, 1], [-0.5, 0, 1]]])


def test_infeasible_intervals(dtype):
    nodes = np.repeat(line(dtype), 4, axis=0)
    arc = np.array([[0, 2, 4], [1, 1.5, 2], [0.25, 0.5, 3], [1, 3.5, 4]], dtype)
    fixed = np.array([[0, 0, 0], [1, 0, 1], [0, 1, 0], [0, 1, 0]], bool)
    result = train.run(nodes, nodes * 0, np.tile([1, 5, 2], (4, 1)), arc, 1, 1, [3, 1, 1, 1], 1, 4, fixed)
    exact(result.infeasible, True)
    exact(result.spacing_error, [1, 0.5, 0.75, 0.5])
    exact(result.arc_length, arc)
    exact(result.relative_speed, ~fixed)
    for field in (result.node_impulse, result.pair_impulse, result.constraint_impulse):
        exact(field, 0)


@pytest.mark.parametrize('capacity', [0, 4])
def test_empty(dtype, capacity):
    nodes = line(dtype)
    ids = np.full((1, capacity), -1)
    result = train.run(nodes, nodes, ids, np.nan, np.nan, 0, 1, 1, 1, external_force=np.nan)
    exact(result.slider_id, ids)
    exact(result.segment, -1)
    for name, value in result._asdict().items():
        if name not in ('slider_id', 'segment'):
            exact(value, 0)


def test_collapsed(dtype):
    nodes = line(dtype, [3, 3, 3])
    result = train.run(nodes, nodes, [[0, 1]], 1, 1, 1, 1, 1, 3)
    exact(result.infeasible, True)
    exact(result.segment, -1)
    exact(result.position, line(dtype, [3, 3]))
    exact(result.velocity, 0)
    exact(result.node_impulse, 0)


def test_insufficient_sweeps_and_retry(dtype):
    nodes = line(dtype, [0, 10])
    inputs = (nodes, nodes * 0, [[3, 2, 1]], [2, 5, 8], [6, 0, -6], 1, 1, 1)
    result = train.run(*inputs, iterations=1)
    exact(result.infeasible, False)
    exact(result.order_rejected, True)
    exact(result.arc_length, [[2, 5, 8]])
    exact(result.relative_speed, [[6, 0, -6]])
    exact(result.node_impulse, 0)
    exact(result.constraint_impulse, 0)
    exact(result.pair_impulse, 0)
    retry = train.run(*inputs, iterations=2)
    exact(retry.order_rejected, False)
    exact(retry.arc_length, [[4.5, 4.75, 5.75]])
    exact(retry.spacing_error, [0.75])


def test_mixed_rows(dtype):
    group = np.arange(129) % 4
    nodes = np.repeat(line(dtype), len(group), axis=0)
    ids = np.array([[9, 3], [-1, -1], [9, -1], [9, 3]])[group]
    gap = np.array([1, 1, 1, 5])[group]
    step = np.array([1, 1, 0.25, 1])[group]
    result = train.run(nodes, nodes * 0, ids, [1, 3], [2, -1], [1, 3], gap, step, 2)
    exact(result.active_count, np.array([2, 0, 1, 2])[group])
    exact(result.infeasible, group == 3)
    exact(result.order_rejected, False)
    exact(result.arc_length, np.array([[1.5, 2.5], [0, 0], [1.5, 0], [1, 3]])[group])
    exact(result.relative_speed, np.array([[0.5, -0.5], [0, 0], [2, 0], [2, -1]])[group])
    exact(result.node_impulse, (group == 0)[:, None, None] * line(dtype, [0.375, 0, -0.375]))


def test_zero_gap_then_separation(dtype):
    nodes = line(dtype)
    result = train.run(nodes, nodes * 0, [[0, 1]], [1, 3], [2, -2], 1, 0, 1, 1)
    exact(result.arc_length, [[2, 2]])
    exact(result.pair_impulse, [[1, 0]])
    exact(result.node_impulse, 0)
    next_step = train.run(nodes, nodes * 0, result.slider_id, result.arc_length, [-1, 1], 1, 0, 1, 2)
    exact(next_step.arc_length, [[1, 3]])
    exact(next_step.pair_impulse, 0)
    exact(next_step.constraint_impulse, 0)
    exact(next_step.node_impulse, 0)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_batched_center_of_mass(dtype, nenv):
    rng = np.random.default_rng(5501)
    nodes = np.repeat(line(dtype), nenv, axis=0)
    ids = np.tile([20, 6], (nenv, 1))
    speed = rng.uniform(0.75, 1.25, (nenv, 2)).astype(dtype)
    speed[:, 1] *= -1
    mass = rng.uniform(1, 2, (nenv, 2)).astype(dtype)
    gap = rng.uniform(1.1, 1.3, nenv).astype(dtype)
    result = train.run(nodes, nodes * 0, ids, [1, 3], speed, mass, gap, 1, 1)
    for value in result:
        if value.dtype.kind == 'f':
            assert value.dtype == dtype
    mass, speed, gap = (value.astype(np.float64) for value in (mass, speed, gap))
    center = np.sum(mass * (speed + [1, 3]), axis=1) / mass.sum(axis=1)
    offset = gap / mass.sum(axis=1)
    arc = np.column_stack((center - mass[:, 1] * offset, center + mass[:, 0] * offset))
    rate = arc - [1, 3]
    impulse = mass * (rate - speed)
    left = -impulse[:, 0, None] * np.column_stack((1 - arc[:, 0] / 2, arc[:, 0] / 2, np.zeros(nenv)))
    right = -impulse[:, 1, None] * np.column_stack((np.zeros(nenv), 2 - arc[:, 1] / 2, arc[:, 1] / 2 - 1))
    exact(result.segment, np.tile([0, 1], (nenv, 1)))
    exact(result.infeasible, False)
    exact(result.node_impulse[..., 1:], 0)

    def check(actual, reference, scale=None):
        bound = 16 * np.finfo(dtype).eps * (1 + (abs(reference) if scale is None else scale))
        ratio = abs(actual.astype(np.float64) - reference) / bound
        assert np.all(ratio <= 1), ratio.max()

    check(result.arc_length, arc)
    check(result.relative_speed, rate)
    check(result.fraction, arc / 2 - [0, 1])
    check(result.pair_impulse[:, 0], -impulse[:, 0])
    check(result.constraint_impulse, impulse)
    check(result.node_impulse[..., 0], left + right, abs(left) + abs(right))
    final = np.sum(mass * result.relative_speed, axis=1) + result.node_impulse[..., 0].astype(float).sum(axis=1)
    budget = np.sum(abs(mass * rate), axis=1) + np.sum(abs(left) + abs(right), axis=1)
    check(final, np.sum(mass * speed, axis=1), budget)


@pytest.mark.parametrize('invalid', [dict(slider_id=[[3, 3]]), dict(slider_id=[[-2, 0]]), dict(mass=0),
                                     dict(min_spacing=-1), dict(dt=0), dict(iterations=True), dict(fixed=1)])
def test_invalid(invalid):
    nodes = line(np.float32)
    inputs = dict(slider_id=[[0, 1]], arc_length=[1, 3], relative_speed=0, mass=1, min_spacing=1, dt=1, iterations=1)
    with pytest.raises(ValueError):
        train.run(nodes, nodes, **(inputs | invalid))


def _line(*coordinates):
    return np.array([[[value, 0, 0] for value in coordinates]], np.float32)


def _case(case):
    nodes = _line(0, 2, 4)
    if case == 'unequal':
        return nodes, nodes * 0, [[61, 7]], [1, 3], [2, -1], [1, 3], 1, 1, 3
    if case == 'cascade':
        nodes = _line(0, 8)
        return nodes, nodes * 0, [[8, -1, 12, 3]], [6, np.nan, 2, 4], [-4, 0, 4, 0], [1, 0, 1, 1], 1, .5, 3
    if case == 'ties':
        ids = np.array([[16777216, 16777217, -1], [16777217, 16777216, -1]], np.int32)
        nodes = np.repeat(nodes, 2, axis=0)
        return nodes, nodes * 0, ids, [2, 2, np.inf], 0, [1, 1, np.nan], 1, 1, 1
    if case == 'pins':
        return (nodes, nodes + 1, [[12, 3, 7]], [1, 2, 3], [1, 8, -1], [1, 3, 2], 1, .5, 2,
                [False, True, False], [True, False, True], [[0, 3, 2], [4, 0, 1], [0, -2, 3]])
    if case == 'infeasible':
        nodes = np.repeat(nodes, 4, axis=0)
        arcs = [[0, 2, 4], [1, 1.5, 2], [.25, .5, 3], [1, 3.5, 4]]
        pins = np.array([[0, 0, 0], [1, 0, 1], [0, 1, 0], [0, 1, 0]], bool)
        return nodes, nodes * 0, np.tile([1, 5, 2], (4, 1)), arcs, 1, 1, [3, 1, 1, 1], 1, 4, pins
    if case == 'reject':
        nodes = _line(0, 10)
        return nodes, nodes * 0, [[3, 2, 1]], [2, 5, 8], [6, 0, -6], 1, 1, 1, 1
    if case == 'turn':
        nodes = np.array([[[0, 0, 0], [1, 0, 0], [1, 2, 0], [1, 4, 0]]], np.float32)
        return nodes, nodes * 0, [[8, 3]], [.5, 3.5], [3, -.5], 1, 1.5, 1, 1
    if case == 'shared':
        nodes = np.array([[[0, 0, 0], [2, 0, 0], [2, 2, 0]]], np.float32)
        velocity = np.array([[[0, 0, 0], [0, 0, 2], [0, 0, 4]]], np.float32)
        return nodes, velocity, [[3, 9]], [1, 3.5], [2, 0], [2, 1], .5, 1, 2, False, False, [[0, 0, 0], [2, 0, 0]]
    if case == 'ends':
        nodes = _line(0, 0, 2, 4, 4)
        return nodes, nodes + 2, [[4, 0]], [1, 3], [-3, 2], [2, 1], 1, .5, 3, False, True
    if case == 'oblique':
        nodes = np.array([[[0, 0, 0], [1, 1, 1], [1, 3, 2]]], np.float32)
        return nodes, nodes * .25, [[7]], 1.1, 1.4, 2.3, .6, .8, 2, False, False, [1, -.2, .5]
    assert case == 'permutations'
    group = np.arange(129) % 5
    nodes = np.repeat(nodes, len(group), axis=0)
    nodes[group == 1] = 3
    nodes[group == 3, 1:, 0] += .5
    nodes[-1, 2] = [2, 0, 3]
    ids = np.array([[1, 2, 3], [0, 1, -1], [-1, -1, -1], [5, 2, 4], [2, 3, 1]], np.int32)[group]
    arcs = np.array([[1, 2, 3], [1, 2, 3], [0, 0, 0], [3, 1, 2], [2, 3, 1]], np.float32)[group]
    return nodes, nodes * .5, ids, arcs, [.75, -1, .5], [1, 2, 3], .75, .25 * (group + 1), 3, False, False, [0, 2, 1]


def _compiled(inputs, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.cable.supports.cable_slider_train import kernel as train
    from tests.support import compiled

    data = train._pack(*inputs)
    kernel = train.build(data.node_position.shape[1], data.slider_id.shape[1], inputs[8])
    assert kernel.reads == train.BINDING.reads and kernel.writes == train.BINDING.writes
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    compile_trn2 = compiled.namespace()['compile_trn2']
    batches = []
    for index, args in enumerate(kernel.batches(data)):
        artifacts = folder / str(index)
        artifacts.mkdir()
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(artifacts), simulate_compiled=True)
        assert '--target trn2' in (artifacts / 'log-neuron-cc.txt').read_text()
        stats = resources(artifacts)
        assert Path(neff).stat().st_size > 0 and stats['instructions']['Vector'] > 0
        assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        batches.append(outputs)
    assert len(batches) == (data.nenv + 127) // 128
    values = []
    for name, parts in zip(kernel.writes, zip(*batches, strict=True), strict=True):
        host = getattr(data, name)
        raw = np.concatenate(parts)[:data.nenv]
        assert raw.dtype == (np.float32 if host.dtype == np.float32 else np.int32)
        if host.dtype == bool:
            assert np.isin(raw, [0, 1]).all()
        values.append(raw.reshape(host.shape).astype(host.dtype, copy=False))
    return train.CableSliderTrain(*values)


def _check(actual, expected):
    assert actual._fields == expected._fields
    worst = (0., '')
    for name, got, want in zip(expected._fields, actual, expected, strict=True):
        assert got.shape == want.shape and got.dtype == want.dtype, name
        if want.dtype != np.float32:
            np.testing.assert_array_equal(got, want, err_msg=name)
            continue
        assert np.isfinite(got).all() and np.isfinite(want).all(), name
        bound = 16 * np.finfo(np.float32).eps * (1 + np.abs(want.astype(np.float64)))
        ratio = np.abs(got.astype(np.float64) - want) / bound
        worst = max(worst, (float(ratio.max()), name))
        assert ratio.max() <= 1, (name, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))
        if name not in ('node_impulse', 'spacing_error'):
            inactive = expected.slider_id == -1
            np.testing.assert_array_equal(got[inactive], want[inactive], err_msg=name)
    silent = expected.infeasible | expected.order_rejected | (expected.active_count == 0)
    for value in (actual.node_impulse, actual.constraint_impulse, actual.pair_impulse):
        np.testing.assert_array_equal(value[silent], 0)
    for name in ('arc_length', 'relative_speed', 'fraction'):
        np.testing.assert_array_equal(getattr(actual, name)[expected.at_endpoint],
                                      getattr(expected, name)[expected.at_endpoint])


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case', ['unequal', 'cascade', 'ties', 'pins', 'infeasible', 'reject', 'turn', 'shared',
                                  'ends', 'oblique', 'permutations'])
def test_train(level, case, tmp_path):
    from neuron_sim.cable.supports.cable_slider_train import kernel as train
    from tests.support.kernel_contract_checks import simulator_only

    inputs = _case(case)
    expected = numpy_ref.run(*inputs)
    if level == 'nki':
        with simulator_only():
            actual = train.run(*inputs)
    else:
        actual = _compiled(inputs, tmp_path)
    _check(actual, expected)
    if case == 'cascade':
        np.testing.assert_array_equal(actual.pair_impulse > 0, [[False, False, True, True]])
    if case == 'turn':
        np.testing.assert_array_equal(actual.segment, [[1, 2]])
        np.testing.assert_array_equal(np.sign(actual.constraint_impulse), [[-1, 1]])
        np.testing.assert_array_equal(actual.node_impulse[0, 0], 0)
    if case == 'reject':
        assert actual.order_rejected.all() and not actual.infeasible.any()
    if case == 'pins':
        assert actual.arc_length[0, 1] == 2 and actual.relative_speed[0, 1] == 0
