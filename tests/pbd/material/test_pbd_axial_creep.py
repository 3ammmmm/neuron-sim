"""Closed-form material paths and an independent collinear XPBD reference, then the kernel against the reference.

The kernel cases check all physical outputs on the NKI and compiled trn2 simulators.
"""

import math
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.pbd.material.pbd_axial_creep.reference import pbd_axial_creep
from neuron_sim.pbd.material.pbd_axial_creep.reference import pbd_axial_creep as reference
from tests.support import compiled

CASES = (
    ('sustained', 1, 3, 3), ('reverse', 7, 1, 3), ('variable', 13, 2, 3), ('bounds', 9, 0, 1),
    ('fixed', 5, 2, 1), ('identity', 11, 2, 2), ('withdraw', 7, 1, 3), ('chain', 129, 3, 1),
    ('threshold', 17, 0, 1), ('empty', 3, 1, 1),
)


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _check(actual, expected, dtype):
    assert actual.dtype == dtype
    reference = np.asarray(expected, np.float64)
    ratio = np.abs(actual.astype(np.float64) - reference) / (16 * np.finfo(dtype).eps * (1 + np.abs(reference)))
    assert np.all(ratio <= 1)


def _reference_case(dtype, count=1, edges=1):
    position = np.zeros((count, edges + 1, 3), dtype)
    position[..., 0] = np.arange(edges + 1) * 1.5
    mass = np.ones(position.shape[:2], dtype)
    mass[:, 0] = 0

    def field(value):
        return np.full((count, edges), value, dtype)

    return dict(timestep=0.5, position=position, velocity=np.zeros_like(position), acceleration=np.zeros_like(position),
                inv_mass=mass, original_length=field(1), compliance=field(0), valid=np.ones_like(mass, bool),
                endpoints=np.column_stack((np.arange(edges), np.arange(edges) + 1)),
                constraint_valid=np.ones((count, edges), bool), iterations=3,
                material_id=np.full((count, edges), 12), stress=field(2), threshold=field(1),
                creep_time=field(0.75), min_ratio=field(0.5), max_ratio=field(2))


@pytest.mark.parametrize('load,bound', [(2.5, 2.), (-3., 0.5)])
@pytest.mark.parametrize('iterations', [0, 1, 6])
def test_constant_load(dtype, load, bound, iterations):
    args = _reference_case(dtype)
    args['iterations'] = iterations
    args['stress'].fill(load)
    args['compliance'].fill(0.125)
    elapsed = 0
    for step in (0.25, 0.5, 0.25):
        args['timestep'] = step
        elapsed += step
        result = pbd_axial_creep(**args)
        rest = bound + (1 - bound) * math.exp(-(abs(load) - 1) * elapsed / 0.75)
        _check(result.history.rest_length, rest, dtype)
        _check(result.history.accumulated_creep, abs(rest - 1), dtype)
        change = (rest - 1.5) / (1 + 0.125 / step**2) if iterations else 0
        _check(result.multiplier, change, dtype)
        _check(result.position[0, 1], [1.5 + change, 0, 0], dtype)
        _check(result.velocity[0, 1], [change / step, 0, 0], dtype)
        args['history'] = result.history
    args.pop('history')
    args['timestep'] = elapsed
    whole = pbd_axial_creep(**args)
    _check(whole.history.rest_length, rest, dtype)
    _check(whole.history.accumulated_creep, abs(rest - 1), dtype)


def test_hold_unload_reverse(dtype):
    args = _reference_case(dtype)
    args['creep_time'].fill(0.5 / math.log(2))
    for load, rest, travel in [(2, 1.5, 0.5), (2, 1.75, 0.75), (0, 1.75, 0.75),
                               (-1, 1.75, 0.75), (-2, 1.125, 1.375)]:
        args['stress'].fill(load)
        result = pbd_axial_creep(**args)
        _check(result.history.rest_length, rest, dtype)
        _check(result.history.accumulated_creep, travel, dtype)
        _check(result.position[0, 1], [rest, 0, 0], dtype)
        _check(result.velocity[0, 1, 0], (rest - float(args['position'][0, 1, 0])) * 2, dtype)
        if abs(load) <= 1:
            np.testing.assert_array_equal(result.history.rest_length, args['history'].rest_length)
            np.testing.assert_array_equal(result.history.accumulated_creep, args['history'].accumulated_creep)
        args.update(position=result.position, velocity=result.velocity, history=result.history)


@pytest.mark.parametrize('load', [-1000, -1.01, -1, -0.99, 0, 0.99, 1, 1.01, 1000])
def test_threshold_and_limits(dtype, load):
    args = _reference_case(dtype, 3)
    args['stress'].fill(load)
    args['duration'] = np.array([[0], [0.125], [0.5]], dtype)
    args['original_length'].fill(2)
    state = pbd_axial_creep(**args).history
    target = 4 if load > 0 else 1
    excess = max(0, abs(float(dtype(load))) - 1)
    expected = [target + (2 - target) * math.exp(-excess * time / 0.75) for time in (0, 0.125, 0.5)]
    _check(state.rest_length[:, 0], expected, dtype)
    _check(state.accumulated_creep[:, 0], np.abs(np.array(expected) - 2), dtype)
    assert np.all((state.rest_length >= 1) & (state.rest_length <= 4))
    assert state.rest_length[0, 0] == 2
    if not excess:
        np.testing.assert_array_equal(state.rest_length, 2)
        np.testing.assert_array_equal(state.accumulated_creep, 0)


def test_withdraw_and_replace(dtype):
    args = _reference_case(dtype, 5, 2)
    old = pbd_axial_creep(**args).history
    snapshot = tuple(field.copy() for field in old)
    args['constraint_valid'][:, 0] = False
    args['stress'][:, 0] = np.nan
    args['constraint_valid'][:, 1] = False
    args['velocity'][:, 1, 1] = 1
    args['acceleration'][:, 1, 1] = 2
    off = pbd_axial_creep(**args, history=old)
    np.testing.assert_array_equal(off.history.rest_length, old.rest_length)
    np.testing.assert_array_equal(off.history.accumulated_creep, old.accumulated_creep)
    np.testing.assert_array_equal(off.multiplier, 0)
    np.testing.assert_array_equal(off.position, off.predicted_position)
    np.testing.assert_array_equal(off.position[:, 1, 1], 1)
    np.testing.assert_array_equal(off.velocity[:, 1, 1], 2)
    args['constraint_valid'].fill(True)
    args['stress'].fill(0)
    args['material_id'][1, 0] += 1
    args['original_length'][2, 0] = 1.25
    args['endpoints'] = np.array([[1, 0], [0, 2]])
    state = pbd_axial_creep(**args, history=off.history).history
    expected = old.rest_length.copy()
    expected[1:3, 0] = [1, 1.25]
    expected[:, 1] = 1
    np.testing.assert_array_equal(state.rest_length, expected)
    np.testing.assert_array_equal(state.accumulated_creep, expected - args['original_length'])
    args['material_id'].fill(0)
    np.testing.assert_array_equal(state.material_id[:, 0], [12, 13, 12, 12, 12])
    for field, saved in zip(old, snapshot, strict=True):
        np.testing.assert_array_equal(field, saved)


@pytest.mark.parametrize('count,rounds', [(1, 1), (7, 2), (129, 5)])
def test_shared_chain(dtype, count, rounds):
    args = _reference_case(dtype, count, 2)
    args['iterations'] = rounds
    rows = np.arange(count)
    args['stress'][:, 0] = 1.25 + rows / 100
    args['stress'][:, 1] = -1.5
    args['compliance'][:] = [0.125, 0.25]
    args['inv_mass'][:, 2] = 2
    args['constraint_valid'][:, 1] = rows % 5 != 2
    args['valid'][:, 2] = rows % 7 != 3
    args['velocity'][:, 1, 0] = 0.25
    args['acceleration'][:, 2, 0] = -0.5
    result = pbd_axial_creep(**args)
    expected = np.zeros((count, 3))
    predicted = np.zeros_like(expected)
    lengths = np.ones((count, 2))
    multipliers = np.zeros_like(lengths)
    for row in rows:
        present = row % 7 != 3
        enabled = present and row % 5 != 2
        predicted[row] = [0, 1.625, 2.875 if present else 0]
        middle, right = predicted[row, 1:]
        lengths[row, 0] = 2 - math.exp(-(float(args['stress'][row, 0]) - 1) / 1.5)
        if enabled:
            lengths[row, 1] = 0.5 + 0.5 * math.exp(-1 / 3)
        for _ in range(rounds):
            first = (lengths[row, 0] - middle - 0.5 * multipliers[row, 0]) / 1.5
            middle += first
            multipliers[row, 0] += first
            if enabled:
                second = (lengths[row, 1] - (right - middle) - multipliers[row, 1]) / 4
                middle -= second
                right += 2 * second
                multipliers[row, 1] += second
        expected[row] = [0, middle, right]
    speed = 2 * (expected - args['position'][..., 0].astype(float))
    speed[~args['valid']] = 0
    _check(result.history.rest_length, lengths, dtype)
    _check(result.history.accumulated_creep, np.abs(lengths - 1), dtype)
    _check(result.multiplier, multipliers, dtype)
    for field, ref in ((result.predicted_position, predicted), (result.position, expected),
                             (result.velocity, speed)):
        _check(field[..., 0], ref, dtype)
        np.testing.assert_array_equal(field[..., 1:], 0)
        np.testing.assert_array_equal(field[:, 0], 0)
        np.testing.assert_array_equal(field[~args['valid']], 0)
    inactive = ~args['constraint_valid'] | ~args['valid'][:, 1:]
    np.testing.assert_array_equal(result.multiplier[inactive], 0)
    np.testing.assert_array_equal(result.history.rest_length[inactive], 1)


def test_empty(dtype):
    result = pbd_axial_creep(**_reference_case(dtype, 7, 0))
    assert result.history.rest_length.shape == result.multiplier.shape == (7, 0)
    np.testing.assert_array_equal(result.velocity, 0)


@pytest.mark.parametrize('field,value', [('duration', -0.1), ('duration', 0.6), ('stress', np.nan),
                                         ('creep_time', 0), ('threshold', -1), ('min_ratio', 0),
                                         ('max_ratio', 0.9), ('original_length', -1)])
def test_invalid_material(field, value):
    args = _reference_case(np.float64)
    args[field] = np.array([[value]], np.float64)
    with pytest.raises(ValueError, match='creep parameters'):
        pbd_axial_creep(**args)


def _kernel_case(name, count, rounds):
    rng = np.random.default_rng(191)
    edges = 0 if name == 'empty' else 2
    pairs = np.column_stack((np.arange(edges), np.arange(edges) + 1)).astype(np.int32)
    position = np.zeros((count, 3, 3), np.float32)
    position[..., 0] = [0., 1.5, 2.75]
    velocity = np.zeros_like(position)
    acceleration = np.zeros_like(position)
    mass = np.ones((count, 3), np.float32)
    mass[:, 0] = 0
    if name == 'fixed':
        mass[::2] = 0
        position[1::2, 1] = position[1::2, 0]
    if name == 'chain':
        position += rng.uniform(-.2, .2, position.shape).astype(np.float32)
        velocity[:] = rng.uniform(-.1, .1, velocity.shape)
        acceleration[:] = rng.uniform(-.5, .5, acceleration.shape)
        mass[:, 1:] = rng.uniform(.5, 2, (count, 2))

    def field(value):
        return np.full((count, edges), value, np.float32)

    args = dict(timestep=np.float32(.5), position=position, velocity=velocity, acceleration=acceleration,
                inv_mass=mass, original_length=field(1), compliance=field(.0625), endpoints=pairs,
                valid=np.ones_like(mass, bool), constraint_valid=np.ones((count, edges), bool), iterations=rounds,
                material_id=np.full((count, edges), 2**24, np.int32), stress=field(2), threshold=field(.5),
                creep_time=field(.75), min_ratio=field(.5), max_ratio=field(2))
    if name == 'chain':
        for key, low, high in (('stress', -4, 4), ('threshold', .1, .8), ('creep_time', .2, 1),
                               ('min_ratio', .35, .8), ('max_ratio', 1.1, 2), ('compliance', 0, .2),
                               ('duration', 0, .5), ('original_length', .8, 1.25)):
            args[key] = rng.uniform(low, high, (count, edges)).astype(np.float32)
    if name == 'bounds':
        args['stress'][:] = [100, -100]
    if name == 'threshold':
        args['stress'][:] = np.resize([-.5, .5, .49, -.51, .5001, 0], (count, edges))
    return args


def _change(args, name, frame):
    if name == 'reverse':
        args['stress'].fill((2., 0., -3.)[frame])
    elif name == 'variable':
        args['timestep'] = np.float32((.5, .25, .375)[frame])
        args['duration'] = np.full_like(args['stress'], args['timestep'] / 2)
        args['duration'][::2, 0] = 0
        args['creep_time'][:, 1] = .25 + frame * .125
        args['max_ratio'][:, 0] = 2 + frame * .25
    elif name == 'identity' and frame:
        args['stress'].fill(0)
        args['endpoints'][:] = [[1, 0], [0, 2]]
        args['material_id'][::3, 0] += 1
        args['original_length'][1::3, 0] = 1.125
    elif name == 'withdraw':
        args['constraint_valid'][::2, 0] = frame != 1
        args['valid'][1::2, 2] = frame != 1
        args['stress'].fill(2)
        if frame == 1:
            args['stress'][::2, 0] = np.nan
            args['stress'][1::2, 1] = np.nan


def _compiled(args, path):
    from neuron_sim.pbd.material.pbd_axial_creep import kernel as device
    helper = compiled.namespace()
    kernel, data = device.bind(**args)
    batches = []
    for index, inputs in enumerate(kernel.batches(data)):
        folder = path / str(index)
        folder.mkdir(parents=True)
        neff, outputs = helper['compile_trn2'](kernel.function, *inputs, artifacts_dir=str(folder),
                                               simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert len(outputs) == 10
        assert outputs[-1].dtype == np.int32 and not outputs[-1].any()
        assert outputs[4].dtype == outputs[5].dtype == np.int32
        assert all(tile.shape[:2] == (128, 1) for tile in outputs)
        pairs = np.sort(args['endpoints'], axis=1)
        np.testing.assert_array_equal(outputs[5][:, 0, :len(pairs)], np.broadcast_to(pairs, (128, len(pairs), 2)))
        batches.append(outputs)
    assert len(batches) == (data.nenv + 127) // 128
    return device.unpack(batches, data.nenv, args['endpoints'], args['material_id'])


def _compare(actual, expected, args):
    fixed = ~args['valid'] | (args['inv_mass'] == 0)
    active = args['constraint_valid'] & args['valid'][:, args['endpoints']].all(axis=-1)
    inactive = ~active | (args['inv_mass'][:, args['endpoints']].sum(axis=-1) == 0)
    for name in (*expected._fields[:-1], *expected.history._fields):
        got, ref = (getattr(step if name in step._fields else step.history, name) for step in (actual, expected))
        assert got.shape == ref.shape and got.dtype == ref.dtype
        if got.dtype.kind in 'iu' or name == 'original_length':
            np.testing.assert_array_equal(got, ref)
            continue
        assert got.dtype == np.float32 and np.isfinite(got).all()
        if name in ('position', 'velocity', 'predicted_position'):
            np.testing.assert_array_equal(got[fixed].view(np.uint32), ref[fixed].view(np.uint32))
        elif name == 'multiplier':
            np.testing.assert_array_equal(got[inactive], ref[inactive])
        else:
            frozen = ~active | (np.abs(args['stress']) <= args['threshold']) | (args.get('duration', 1) == 0)
            np.testing.assert_array_equal(got[frozen].view(np.uint32), ref[frozen].view(np.uint32))
        error = np.abs(got.astype(np.float64) - ref)
        bound = 16 * np.finfo(np.float32).eps * (np.abs(ref.astype(np.float64)) + 1)
        ratio = error / bound
        assert np.all(ratio <= 1), name


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('name,count,rounds,frames', CASES, ids=[case[0] for case in CASES])
def test_frame(level, name, count, rounds, frames, tmp_path):
    from neuron_sim.pbd.material.pbd_axial_creep import kernel as device
    args = _kernel_case(name, count, rounds)
    for frame in range(frames):
        _change(args, name, frame)
        expected = reference(**args)
        actual = device.pbd_axial_creep(**args) if level == 'nki' else _compiled(args, tmp_path / str(frame))
        _compare(actual, expected, args)
        if name == 'sustained':
            exact = 2 - np.exp(-(frame + 1))
            assert np.all(np.abs(actual.history.rest_length - exact) <= 16 * np.finfo(np.float32).eps * (exact + 1))
        if name == 'bounds':
            np.testing.assert_array_equal(actual.history.rest_length, np.broadcast_to([2., .5], (count, 2)))
        args.update(history=actual.history, position=actual.position, velocity=actual.velocity)


@pytest.mark.simulator
def test_nki_bad_environment_is_local():
    from neuron_sim.pbd.material.pbd_axial_creep import kernel as device
    args = _kernel_case('fixed', 7, 1)
    args['duration'] = np.full_like(args['stress'], .5)
    args['duration'][1, 0] = .75
    args['threshold'][2, 1] = -1
    args['stress'][3, 0] = np.nan
    args['constraint_valid'][4, 1] = False
    args['creep_time'][4, 1] = 0
    kernel, data = device.bind(**args)
    outputs = kernel.simulate_batch(*next(kernel.batches(data)))
    np.testing.assert_array_equal(outputs[-1][:7, 0, 0, 0], [0, 1, 1, 1, 0, 0, 0])
    with pytest.raises(ValueError, match='invalid active creep'):
        device.unpack([outputs], data.nenv, args['endpoints'], args['material_id'])
