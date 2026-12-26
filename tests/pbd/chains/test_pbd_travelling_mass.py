"""Exercise the same resident frame on the NKI and compiled simulators.

Piecewise arc solutions, nodal momentum budgets and hand-solved distance sweeps.
"""

import math
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.pbd.chains.pbd_travelling_mass.reference import LoadHistory
from neuron_sim.pbd.chains.pbd_travelling_mass.reference import pbd_travelling_mass as reference
from neuron_sim.pbd.chains.pbd_travelling_mass.reference import pbd_travelling_mass
from tests.support import compiled


def _scene(case, size):
    rng = np.random.default_rng(190)
    coords = [0, 1, 3, 4]
    if case == 'knots':
        coords = [0, 0, 2, 2, 4, 4]
    count = len(coords)
    position = np.zeros((size, count, 3), np.float32)
    position[..., 0] = coords
    velocity = rng.uniform(-.5, .5, position.shape).astype(np.float32)
    acceleration = rng.uniform(-.25, .25, position.shape).astype(np.float32)
    mass = np.full((size, count), 2, np.float32)
    fixed = np.zeros_like(mass, bool)
    valid = ~fixed
    path = np.arange(count, dtype=np.int32)
    slots = 0 if case == 'empty' else 2
    arc = rng.uniform(-1, 5, (size, slots)).astype(np.float32)
    loads = rng.uniform(.5, 2, arc.shape).astype(np.float32)
    enabled = np.ones_like(arc, bool)
    prescribed = rng.uniform(-1, 1, (*arc.shape, 3)).astype(np.float32)
    history = None
    pairs = np.empty((0, 2), np.int32)
    iterations = 0
    if case == 'relocate':
        arc[:] = [1.5, 3.5]
        velocity.fill(0)
        acceleration.fill(0)
        velocity[:, 1, 0] = 3
        prescribed.fill(0)
        prescribed[:, 0, 0] = 3
    elif case == 'swap':
        nodes = np.broadcast_to([[0, 1], [2, 3]], (size, 2, 2))
        shares = np.broadcast_to(np.array([[1, .25], [.5, 1]], np.float32), nodes.shape)
        history = LoadHistory(nodes, shares)
        arc[:] = [4.5, -.25]
        prescribed = None
        enabled[1::2, 1] = False
    elif case == 'shared':
        arc[:] = [1.25, 2.75]
        mass[:, 2] = 0
        fixed[:, 1] = True
        pairs = np.array([[1, 2], [2, 3]])
        iterations = 1
    elif case == 'sweeps':
        pairs = np.array([[2, 1], [0, 1], [2, 3]])
        iterations = 2
        fixed[:, 0] = True
        position[:, 0, 1] = -0.
        position[:, 2, 1] = .375
        velocity[:, 0] = np.nan
    elif case == 'knots':
        arc[:] = np.array([[-1, 0], [2, 2.5], [4, 10]])
    elif case == 'axis':
        position[:, 1, 0] = arc[:, 0] = np.linspace(.1, 30, size)
        position[:, 2:, 0] = [50, 51]
        arc[:, 1] = np.nextafter(arc[:, 0], np.float32(np.inf))
        velocity.fill(0)
        acceleration.fill(0)
        prescribed = None
    elif case == 'collapsed':
        position.fill(1)
        arc.fill(9)
        velocity.fill(0)
        acceleration.fill(0)
        prescribed = None
        pairs = np.array([[0, 1], [2, 2]])
        iterations = 1
    elif case == 'padding':
        position += rng.uniform(-.3, .3, position.shape).astype(np.float32)
        path = np.array([3, 1, 2, 0, 1])
        valid[::4, 2] = False
        position[~valid] = np.nan
        mass[~valid] = np.nan
        enabled[1::3, 0] = False
        arc[~enabled] = np.nan
        prescribed[~enabled] = np.nan
        loads[::4] = np.nan
        pairs = np.array([[0, 2]])
        iterations = 1
    elif case == 'empty':
        mass[:, 0] = 0
        pairs = np.array([[0, 2], [1, 3]])
        iterations = 1
    elif case == 'replace':
        nodes = np.broadcast_to([[2, 1], [1, 0]], (size, 2, 2))
        shares = np.broadcast_to(np.array([[1, 1], [1, .5]], np.float32), nodes.shape)
        history = LoadHistory(nodes, shares)
        enabled[:, 1] = False
        fixed[:, 2] = True
        loads[:, 0] = 3
        arc[:, 0] = 2.5
    rest = np.full((size, len(pairs)), 1.25, np.float32)
    constraints = np.ones_like(rest, bool)
    constraints[1::3, :1] = False
    rest[~constraints] = np.nan
    return dict(timestep=np.float32(.5), position=position, velocity=velocity, acceleration=acceleration, mass=mass,
                fixed=fixed, valid=valid, path=path, arc_length=arc, load_mass=loads, load_valid=enabled,
                endpoints=pairs, rest_length=rest, constraint_valid=constraints, iterations=iterations,
                load_velocity=prescribed, history=history)


def _check(actual, expected, scene):
    assert actual.history.nodes.dtype == expected.history.nodes.dtype
    np.testing.assert_array_equal(actual.history.nodes, expected.history.nodes)
    for name, value, truth in zip(('shares', *expected._fields[1:]), (actual.history.shares, *actual[1:]),
                                  (expected.history.shares, *expected[1:]), strict=True):
        assert value.shape == truth.shape and value.dtype == truth.dtype == np.float32
        if not value.size:
            continue
        assert np.isfinite(value).all() and np.isfinite(truth).all(), name
        truth = truth.astype(np.float64)
        error = np.abs(value - truth)
        ratio = error / (16 * np.finfo(np.float32).eps * (1 + np.abs(truth)))
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, worst, value[worst], truth[worst])
    static = scene['fixed'] | ~scene['valid'] | (expected.mass == 0)
    for name in ('position', 'predicted_position', 'velocity', 'inherited_velocity'):
        assert getattr(actual, name)[static].tobytes() == getattr(expected, name)[static].tobytes(), name
    for impulse in (actual.transfer_impulse, actual.projection_impulse):
        assert not impulse[~scene['fixed']].any()
    if expected.position.tobytes() == expected.predicted_position.tobytes():
        assert actual.position.tobytes() == actual.predicted_position.tobytes()


def _run(kernel, data, level, folder, slots, dtype):
    from neuron_sim.pbd.chains.pbd_travelling_mass import kernel as travel

    batches = []
    for index, args in enumerate(kernel.batches(data)):
        if level == 'nki':
            outputs = kernel.simulate_batch(*args)
        else:
            from neuronxcc.proto import ir_debug_info_pb2

            tools = compiled.namespace()
            target = folder / str(index)
            target.mkdir(parents=True)
            neff, outputs = tools['compile_trn2'](kernel.function, *args, artifacts_dir=str(target),
                                                  simulate_compiled=True)
            size = Path(neff).stat().st_size
            assert size > 0
            for file in (target / 'sg00').glob('debug_info_asm_*.dbg'):
                ir_debug_info_pb2.ir_debug_info.FromString(file.read_bytes())
        assert outputs[0].dtype == np.int32
        assert all(tile.dtype == np.float32 for tile in outputs[1:])
        assert all(tile.shape[:2] == (128, 1) for tile in outputs)
        batches.append(outputs)
    assert len(batches) == (data.nenv + 127) // 128
    return travel.unpack(batches, data.nenv, slots, dtype)


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,size', [('relocate', 1), ('swap', 7), ('shared', 4), ('sweeps', 5), ('knots', 3),
                                       ('collapsed', 2), ('padding', 129), ('empty', 2), ('replace', 3), ('axis', 128)])
def test_frame(level, case, size, tmp_path, monkeypatch):
    from neuron_sim.pbd.chains.pbd_travelling_mass import kernel as travel

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    scene = _scene(case, size)
    baseline = scene.copy()
    model, _ = travel.bind(**scene)
    kernel = travel.build(model)
    assert 0 < kernel.sbuf_peak <= 212984
    for frame in range(3 if case == 'relocate' else 1):
        current, data = travel.bind(**scene)
        assert current == model
        expected = reference(**baseline)
        actual = _run(kernel, data, level, tmp_path / str(frame), model.slots, scene['path'].dtype)
        _check(actual, expected, scene)
        if case == 'relocate':
            assert actual.history.nodes[0, 0, 0] == (1, 0, 2)[frame]
            for inputs, result in ((scene, actual), (baseline, expected)):
                inputs.update(position=result.position, velocity=result.velocity, mass=result.mass,
                              history=result.history, load_velocity=None)
                if frame == 1:
                    inputs['arc_length'] = np.array([[20, .25]], np.float32)
        if case == 'shared':
            assert actual.transfer_impulse.any() and actual.projection_impulse.any()
        if case == 'axis':
            assert (actual.history.nodes[..., 0] == [0, 1]).all()
            assert (actual.history.shares[:, 0, 0] == 0).all()
        if case == 'swap':
            assert actual.withdrawn_momentum.any() and not actual.added_momentum[1::2, 1].any()


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _case(dtype, points, slots=1, count=1):
    position = np.broadcast_to(np.array(points, dtype), (count, len(points), 3)).copy()
    mass = np.full(position.shape[:2], 2, dtype)
    loads = np.ones((count, slots), dtype)
    return dict(timestep=0.5, position=position, velocity=np.zeros_like(position),
                acceleration=np.zeros_like(position), mass=mass, fixed=np.zeros_like(mass, bool),
                valid=np.ones_like(mass, bool), path=np.arange(len(points)), arc_length=np.zeros_like(loads),
                load_mass=loads, load_valid=np.ones_like(loads, bool), endpoints=np.empty((0, 2), int),
                rest_length=np.empty((count, 0), dtype), constraint_valid=np.empty((count, 0), bool), iterations=0)


def _reference_check(actual, expected):
    reference = np.asarray(expected, float)
    assert actual.shape == reference.shape
    ratio = abs(actual.astype(float) - reference) / (16 * np.finfo(actual.dtype).eps * (1 + abs(reference)))
    peak = ratio.max(initial=0)
    assert peak <= 1


def _advance(case, result):
    case.update(position=result.position, velocity=result.velocity, mass=result.mass, history=result.history)


@pytest.mark.parametrize('count', [1, 7, 129])
def test_piecewise_ledger(dtype, count):
    case = _case(dtype, [[3, 4, 0], [0, 0, 0], [3, 4, 2], [3, 0, 0]], 5, count)
    case['path'] = [1, 3, 0, 2]
    rng = np.random.default_rng(90)
    case['position'][:, 2, 2] = rng.integers(1, 9, count) / 2
    case['arc_length'][:] = rng.uniform(-1, 12, (count, 5))
    case['load_mass'][:] = rng.uniform(0, 3, (count, 5))
    case['velocity'][:] = rng.uniform(-1, 1, case['velocity'].shape)
    case['load_velocity'] = rng.uniform(-1, 1, (count, 5, 3)).astype(dtype)
    case['fixed'][::2, 3] = True
    case['load_valid'][1::3, 2] = False
    case['load_mass'][~case['load_valid']] = np.nan
    mass = case['mass'].astype(float)
    momentum = mass[..., None] * case['velocity']
    momentum[case['fixed']] = 0
    carried = np.zeros_like(case['load_velocity'], float)
    shares = np.zeros((count, 5, 2))
    nodes = np.zeros_like(shares, int)
    for env, points in enumerate(case['position'].astype(float)):
        for slot, arc in enumerate(case['arc_length'][env].astype(float)):
            if not case['load_valid'][env, slot]:
                continue
            remaining = max(0, arc)
            for left, right in ((1, 3), (3, 0), (0, 2)):
                span = math.dist(points[left], points[right])
                if remaining <= span or right == 2:
                    break
                remaining -= span
            fraction = min(remaining / span, 1)
            amount = float(case['load_mass'][env, slot])
            carried[env, slot] = amount * case['load_velocity'][env, slot].astype(float)
            nodes[env, slot] = left, right
            shares[env, slot] = amount * (1 - fraction), amount * fraction
            for node, weight in ((left, 1 - fraction), (right, fraction)):
                mass[env, node] += amount * weight
                momentum[env, node] += weight * carried[env, slot]
    support = np.where(case['fixed'][..., None], momentum, 0)
    speed = (momentum - support) / mass[..., None]
    result = pbd_travelling_mass(**case)
    assert all(value.dtype == dtype for value in (*result[1:], result.history.shares))
    active = case['load_valid']
    np.testing.assert_array_equal(result.history.nodes[active], nodes[active])
    _reference_check(result.history.shares, shares)
    _reference_check(result.mass, mass)
    _reference_check(result.added_momentum, carried)
    _reference_check(result.transfer_impulse, support)
    _reference_check(result.inherited_velocity, speed)
    _reference_check(result.position, case['position'] + 0.5 * speed)
    _reference_check(result.velocity, speed)
    np.testing.assert_array_equal(result.position[case['fixed']], case['position'][case['fixed']])
    np.testing.assert_array_equal(result.velocity[case['fixed']], 0)


def test_cross_deformed_path_and_reverse(dtype):
    case = _case(dtype, [[0, 0, 0], [2, 0, 0], [6, 0, 0], [10, 0, 0]])
    case['velocity'][0, 1, 0] = 2
    case['load_mass'][:] = 4
    case['arc_length'][:] = 1
    first = pbd_travelling_mass(**case, load_velocity=np.array([[[2, 0, 0]]], dtype))
    _reference_check(first.mass, [[4, 4, 2, 2]])
    _reference_check(first.position[..., 0], [[0.5, 3, 6, 10]])
    _advance(case, first)
    case['arc_length'][:] = 7.5
    second = pbd_travelling_mass(**case)
    _reference_check(second.mass, [[2, 2, 4, 4]])
    _reference_check(second.withdrawn_momentum, [[[6, 0, 0]]])
    _reference_check(second.added_momentum, [[[6, 0, 0]]])
    _reference_check(second.velocity[..., 0], [[1, 2, 0.75, 0.75]])
    _advance(case, second)
    case['arc_length'][:] = 0.75
    third = pbd_travelling_mass(**case)
    _reference_check(third.mass, [[5, 3, 2, 2]])
    _reference_check(third.inherited_velocity[..., 0], [[0.85, 19 / 12, 0.75, 0.75]])
    _reference_check((third.mass[..., None] * third.velocity).sum(axis=1), [[12, 0, 0]])
    _advance(case, third)
    case['load_valid'][:] = False
    last = pbd_travelling_mass(**case)
    np.testing.assert_array_equal(last.mass, [[2, 2, 2, 2]])
    _reference_check(last.withdrawn_momentum[..., 0], [[3 * 0.85 + 19 / 12]])
    np.testing.assert_array_equal(last.added_momentum, 0)


def test_simultaneous_swap_with_support(dtype):
    case = _case(dtype, [[0, 0, 0], [2, 0, 0], [4, 0, 0]], 2)
    case['fixed'][0, 1] = True
    case['load_mass'][:] = [2, 6]
    case['arc_length'][:] = [0, 4]
    initial = pbd_travelling_mass(**case, load_velocity=np.array([[[0, 2, 0], [0, 0, -4]]], dtype))
    _advance(case, initial)
    case['arc_length'][:] = [100, -1]
    swapped = pbd_travelling_mass(**case)
    _reference_check(swapped.mass, [[8, 2, 4]])
    _reference_check(swapped.added_momentum, [[[0, 2, 0], [0, 0, -18]]])
    _reference_check(swapped.velocity, [[[0, 0.25, -2.25], [0, 0, 0], [0, 0.5, -1.5]]])
    _advance(case, swapped)
    case['position'] = np.array([[[0, 0, 0], [2, 0, 0], [4, 0, 0]]], dtype)
    case['arc_length'][:] = 2
    pinned = pbd_travelling_mass(**case)
    _reference_check(pinned.transfer_impulse, [[[0, 0, 0], [0, 2.5, -16.5], [0, 0, 0]]])
    _reference_check((pinned.mass[..., None] * pinned.velocity + pinned.transfer_impulse).sum(axis=1),
                     [[0, 4, -24]])


@pytest.mark.parametrize(('arc', 'node'), [(-2, 0), (0, 0), (2, 2), (4, 5), (10, 5)])
def test_zero_spans_and_clamping(dtype, arc, node):
    case = _case(dtype, [[coord, 0, 0] for coord in (0, 0, 2, 2, 4, 4)])
    case['arc_length'][:] = arc
    result = pbd_travelling_mass(**case)
    expected = case['mass'].copy()
    expected[:, node] += 1
    np.testing.assert_array_equal(result.mass, expected)


def test_diagonal_after_zero_span_and_repeated_commit(dtype):
    case = _case(dtype, [[0, 0, 0], [0, 0, 2], [0, 0, 2], [0, 3, 6]], 3)
    case['mass'][:] = 0
    case['arc_length'][:] = [3, 4.5, np.nan]
    case['load_mass'][:] = [5, 2, np.nan]
    case['load_valid'][0, 2] = False
    for _ in range(3):
        result = pbd_travelling_mass(**case)
        np.testing.assert_array_equal(result.mass, [[0, 0, 5, 2]])
        np.testing.assert_array_equal(result.history.shares, [[[4, 1], [1, 1], [0, 0]]])
        _advance(case, result)
    case['load_valid'][:] = False
    removed = pbd_travelling_mass(**case)
    np.testing.assert_array_equal(removed.mass, 0)
    np.testing.assert_array_equal(removed.velocity, 0)


def test_prescribed_replacement(dtype):
    case = _case(dtype, [[0, 0, 0], [0, 1, 0]])
    initial = pbd_travelling_mass(**case, load_velocity=np.array([[[3, 0, 0]]], dtype))
    _advance(case, initial)
    case['load_mass'][:] = 2
    case['arc_length'][:] = 10
    result = pbd_travelling_mass(**case, load_velocity=np.array([[[0, 0, 4]]], dtype))
    _reference_check(result.withdrawn_momentum, [[[1, 0, 0]]])
    _reference_check(result.added_momentum, [[[0, 0, 8]]])
    _reference_check(result.mass, [[2, 4]])
    _reference_check(result.velocity, [[[1, 0, 0], [0, 0, 2]]])
    np.testing.assert_array_equal(initial.mass, [[3, 2]])
    np.testing.assert_array_equal(initial.history.shares, [[[1, 0]]])


def test_collapsed_and_padding(dtype):
    case = _case(dtype, [[1, 2, 3]] * 3, count=2)
    case['arc_length'][:] = 5
    case['valid'][1, 1] = False
    case['position'][1, 1] = np.nan
    result = pbd_travelling_mass(**case)
    np.testing.assert_array_equal(result.mass, [[3, 2, 2], [2, 0, 2]])
    np.testing.assert_array_equal(result.position[1, 1], 0)
    np.testing.assert_array_equal(result.velocity, 0)


@pytest.mark.parametrize(('iterations', 'expected'), [(0, [0, 3, 6]), (1, [1/3, 19/6, 31/6]),
                                                      (2, [11/18, 52/18, 88/18])])
def test_loaded_chain_sweeps(dtype, iterations, expected):
    case = _case(dtype, [[0, 0, 0], [3, 0, 0], [6, 0, 0]])
    case['mass'][:] = 1
    case.update(endpoints=np.array([[0, 1], [1, 2]]), rest_length=np.array([[2, 2]], dtype),
                constraint_valid=np.ones((1, 2), bool), iterations=iterations)
    result = pbd_travelling_mass(**case)
    np.testing.assert_array_equal(result.predicted_position, case['position'])
    _reference_check(result.position[0, :, 0], expected)
    _reference_check(result.velocity[0, :, 0], 2 * (np.array(expected) - [0, 3, 6]))
    _reference_check((result.mass[..., None] * result.velocity).sum(axis=1), [[0, 0, 0]])


def test_support_reaction_and_prediction(dtype):
    case = _case(dtype, [[0, 0, 0], [0, 2, 0]])
    case['fixed'][0, 0] = True
    case['acceleration'][:, :, 1] = 4
    case['arc_length'][:] = 1
    case['load_mass'][:] = 4
    case.update(endpoints=np.array([[0, 1]]), rest_length=np.array([[1]], dtype),
                constraint_valid=np.ones((1, 1), bool), iterations=2)
    result = pbd_travelling_mass(**case, load_velocity=np.array([[[0, 2, 0]]], dtype))
    _reference_check(result.predicted_position, [[[0, 0, 0], [0, 3.5, 0]]])
    _reference_check(result.transfer_impulse, [[[0, 4, 0], [0, 0, 0]]])
    _reference_check(result.projection_impulse, [[[0, 20, 0], [0, 0, 0]]])
    _reference_check(result.velocity, [[[0, 0, 0], [0, -2, 0]]])
    np.testing.assert_array_equal(result.position[0, 0], case['position'][0, 0])


def test_empty_slots(dtype):
    case = _case(dtype, [[0, 0, 0], [1, 0, 0]], 0)
    case['mass'][0, 0] = 0
    case['velocity'][:] = 2
    result = pbd_travelling_mass(**case)
    assert result.history.shares.shape == (1, 0, 2)
    np.testing.assert_array_equal(result.mass, case['mass'])
    np.testing.assert_array_equal(result.velocity, [[[0, 0, 0], [2, 2, 2]]])


@pytest.mark.parametrize(('field', 'value'), [('load_mass', -1), ('arc_length', np.inf), ('mass', -1)])
def test_invalid_inputs(dtype, field, value):
    case = _case(dtype, [[0, 0, 0], [1, 0, 0]])
    case[field][:] = value
    with pytest.raises(ValueError):
        pbd_travelling_mass(**case)
