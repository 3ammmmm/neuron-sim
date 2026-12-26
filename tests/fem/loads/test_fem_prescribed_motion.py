"""Per-axis motion and world-origin wrenches in both CPU simulators."""

from pathlib import Path
from tempfile import mkdtemp
from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.fem.loads.fem_prescribed_motion.reference import fem_prescribed_motion
from neuron_sim.fem.loads.fem_prescribed_motion.reference import fem_prescribed_motion as numpy_ref
from tests.support import compiled as compiled_support


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _scalar(mass, position, velocity, internal, external, mask, target, ids, nsupport, dt):
    coordinates, speeds, impulses, reactions = [np.zeros(position.shape) for _ in range(4)]
    forces = np.zeros((len(position), nsupport, 3))
    moments = np.zeros_like(forces)
    for env, node in np.ndindex(mass.shape):
        step = float(dt[env])
        weight = float(mass[env, node])
        for axis in range(3):
            index = env, node, axis
            start = float(position[index])
            predicted = float(velocity[index]) + step * (float(internal[index]) + float(external[index])) / weight
            if not mask[index]:
                speeds[index] = predicted
                coordinates[index] = start + step * predicted
                continue
            coordinates[index] = target[index]
            speeds[index] = (coordinates[index] - start) / step
            impulses[index] = weight * (speeds[index] - predicted)
            reactions[index] = impulses[index] / step
            group = env, ids[env, node]
            forces[group][axis] -= reactions[index]
            first, second = (axis + 1) % 3, (axis + 2) % 3
            moments[group][first] -= position[env, node, second] * reactions[index]
            moments[group][second] += position[env, node, first] * reactions[index]
    return coordinates, speeds, impulses, reactions, forces, moments


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_scalar_and_momentum(dtype, nenv):
    rng = np.random.default_rng(15015)
    shape = (nenv, 9, 3)
    position, velocity, internal, external, target = rng.integers(-12, 13, (5, *shape)).astype(dtype) / 4
    mass = rng.choice([0.5, 1, 2, 4], shape[:2]).astype(dtype)
    dt = rng.choice([0.125, 0.25, 0.5], nenv).astype(dtype)
    mask = rng.integers(2, size=shape, dtype=bool)
    ids = rng.integers(3, size=shape[:2])
    ids[~mask.any(axis=-1)] = -1
    target[~mask] = np.nan
    args = mass, position, velocity, internal, external, mask, target, ids, 4, dt
    expected = _scalar(*args)
    result = fem_prescribed_motion(*args)
    for actual, reference in zip(result, expected, strict=True):
        assert actual.dtype == dtype
        assert_array_equal(actual, reference)
    step = dt[:, None, None].astype(np.float64)
    momentum_change = mass[..., None] * (result.velocity.astype(np.float64) - velocity)
    applied = step * internal + step * external
    assert_array_equal(momentum_change, applied + result.constraint_impulse)
    assert_array_equal(momentum_change.sum(axis=1), applied.sum(axis=1) - step[:, 0] * result.support_force.sum(axis=1))
    assert_array_equal(result.position[mask].tobytes(), target[mask].tobytes())


@pytest.mark.parametrize('speed', [[0, 0, 0], [2, -1, 4]], ids=['stationary', 'constant-speed'])
def test_steady_support(dtype, speed):
    position = np.array([[[1, 2, 3]]], dtype=dtype)
    velocity = np.array([[speed]], dtype=dtype)
    internal = np.array([[[2, -3, 1]]], dtype=dtype)
    external = np.array([[[-1, 5, 3]]], dtype=dtype)
    target = position + 0.5 * velocity
    result = fem_prescribed_motion(4, position, velocity, internal, external, True, target, 0, 1, 0.5)
    assert_array_equal(result.position, target)
    assert_array_equal(result.velocity, velocity)
    assert_array_equal(result.reaction, [[[-1, -2, -4]]])
    assert_array_equal(result.support_force, [[[1, 2, 4]]])
    assert_array_equal(result.support_moment, [[[2, -1, 0]]])


def test_inertial_reaction(dtype):
    position = np.array([[[0, 1, 0]]], dtype=dtype)
    velocity = np.array([[[1, 0, -2]]], dtype=dtype)
    zero = np.zeros_like(position)
    result = fem_prescribed_motion(3, position, velocity, zero, zero, True, [2, 1, 0], 0, 1, 0.5)
    assert_array_equal(result.constraint_impulse, [[[9, 0, 6]]])
    assert_array_equal(result.reaction, [[[18, 0, 12]]])
    assert_array_equal(result.support_force, [[[-18, 0, -12]]])
    assert_array_equal(result.support_moment, [[[-12, 0, 18]]])


def test_slide_release_and_reengage(dtype):
    zero = np.zeros((1, 1, 3), dtype=dtype)
    load = np.array([[[8, 4, -4]]], dtype=dtype)
    slide = fem_prescribed_motion(2, zero, zero, zero, load, [True, False, True], [1, 99, 0], 0, 2, 0.5)
    assert_array_equal(slide.position, [[[1, 0.5, 0]]])
    assert_array_equal(slide.velocity, [[[2, 1, 0]]])
    assert_array_equal(slide.reaction, [[[0, 0, 4]]])
    free = fem_prescribed_motion(2, slide.position, slide.velocity, zero, load, False, np.nan, -1, 2, 0.25)
    assert_array_equal(free.position, [[[1.75, 0.875, -0.125]]])
    assert_array_equal(free.velocity, [[[3, 1.5, -0.5]]])
    for output in free[2:]:
        assert_array_equal(output, 0)
    stop = fem_prescribed_motion(2, free.position, free.velocity, zero, zero, True, free.position, 1, 2, 0.5)
    assert_array_equal(stop.velocity, 0)
    assert_array_equal(stop.support_force, [[[0, 0, 0], [12, 6, -2]]])


def test_shared_support_couple(dtype):
    position = np.array([[[0, 1, 0], [0, -1, 0], [1, 0, 0]]], dtype=dtype)
    zero = np.zeros_like(position)
    load = np.array([[[3, 0, 0], [-3, 0, 0], [0, 0, 2]]], dtype=dtype)
    result = fem_prescribed_motion(1, position, zero, load, zero, True, position, [1, 1, 0], 2, 1)
    assert_array_equal(result.support_force, [[[0, 0, 2], [0, 0, 0]]])
    assert_array_equal(result.support_moment, [[[0, -2, 0], [0, 0, -6]]])


@pytest.mark.parametrize('nnode', [0, 3])
def test_no_supports(dtype, nnode):
    state = np.ones((7, nnode, 3), dtype=dtype)
    result = fem_prescribed_motion(2, state, state, state, state, False, np.nan, -1, 0, 1)
    assert_array_equal(result.velocity, 2)
    assert_array_equal(result.position, 3)
    assert result.support_force.shape == result.support_moment.shape == (7, 0, 3)


@pytest.mark.parametrize('support', [-1, 2])
def test_invalid_active_support(dtype, support):
    zero = np.zeros((1, 1, 3), dtype=dtype)
    with pytest.raises(IndexError):
        fem_prescribed_motion(1, zero, zero, zero, zero, [False, True, False], zero, support, 2, 1)


@pytest.fixture(params=['nki', 'trn2'])
def execute(request, tmp_path, monkeypatch):
    from tests.support.kernel_contract_checks import simulator_only

    if request.param == 'nki':
        def simulate(program, *args):
            with simulator_only():
                return program.run(*args)
        return simulate

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    compile_trn2 = compiled_support.namespace()['compile_trn2']

    def compiled(program, *args):
        def launch(*batch):
            folder = mkdtemp(dir=tmp_path)
            neff, outputs = compile_trn2(program.function, *batch, artifacts_dir=folder, simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            return outputs

        with patch.object(program, 'simulate_batch', side_effect=launch) as traced:
            result = program.run(*args)
            assert traced.call_count == 1 + (len(args[1]) - 1) // (128 * program.G)
            return result
    return compiled


def _check(execute, program, *args):
    expected = numpy_ref(*args[:-1], program.nsupport, args[-1])
    actual = execute(program, *args)
    assert actual._fields == expected._fields
    for name, value, ref in zip(actual._fields, actual, expected, strict=True):
        assert value.shape == ref.shape and value.dtype == ref.dtype == np.float32
        error = np.abs(value.astype(np.float64) - ref)
        ratio = error / ((np.abs(ref.astype(np.float64)) + 1) * 16 * np.finfo(np.float32).eps)
        assert ratio.max(initial=0) <= 1, (name, ratio.max())
    mask = np.broadcast_to(args[5], actual.position.shape)
    assert actual.position[mask].tobytes() == expected.position[mask].tobytes()
    for value in (actual.constraint_impulse, actual.reaction):
        np.testing.assert_array_equal(value[~mask].view(np.uint32), 0)
    return actual


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('nenv,group', [(1, 1), (7, 1), (129, 1), (129, 2)])
def test_mixed_axes(execute, nenv, group):
    from neuron_sim.fem.loads.fem_prescribed_motion import kernel as fem

    rng = np.random.default_rng(115)
    shape = (nenv, 5, 3)
    position, velocity, internal, external, target = rng.integers(-16, 17, (5, *shape)).astype(np.float32) / 4
    mass = rng.choice([.5, 1, 2, 4], shape[:2]).astype(np.float32)
    dt = rng.choice([.125, .25, .5], nenv).astype(np.float32)
    mask = rng.integers(2, size=shape, dtype=bool)
    mask[:, 0] = [True, False, True]
    mask[:, -1] = False
    ids = rng.integers(3, size=shape[:2])
    ids[~mask.any(axis=-1)] = -1
    target[~mask] = np.nan
    program = fem.build(5, 4, group)
    result = _check(execute, program, mass, position, velocity, internal, external, mask, target, ids, dt)
    change = mass[..., None] * (result.velocity - velocity)
    applied = dt[:, None, None] * (internal + external)
    np.testing.assert_array_equal(change, applied + result.constraint_impulse)
    np.testing.assert_array_equal(result.support_force[:, 3], 0)
    np.testing.assert_array_equal(result.support_moment[:, 3], 0)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('speed', [[0, 0, 0], [2, -1, 4]], ids=['fixed', 'moving'])
def test_steady_speed(execute, speed):
    from neuron_sim.fem.loads.fem_prescribed_motion import kernel as fem

    position = np.array([[[1, 2, 3]]], np.float32)
    velocity = np.array([[speed]], np.float32)
    internal = np.array([[[2, -3, 1]]], np.float32)
    external = np.array([[[-1, 5, 3]]], np.float32)
    result = _check(execute, fem.build(1, 1), 4, position, velocity, internal, external, True,
                    position + .5 * velocity, 0, .5)
    np.testing.assert_array_equal(result.support_force, [[[1, 2, 4]]])
    np.testing.assert_array_equal(result.support_moment, [[[2, -1, 0]]])


def _couple(execute):
    from neuron_sim.fem.loads.fem_prescribed_motion import kernel as fem

    position = np.array([[[1, 0, 0], [-1, 0, 0]]], np.float32)
    load = np.array([[[0, 3, 0], [0, -3, 0]]], np.float32)
    zero = np.zeros_like(load)
    return _check(execute, fem.build(2, 2), 2, position, zero, zero, load, True, position, 1, .25)


@pytest.mark.simulator
@pytest.mark.compiled
def test_shared_couple(execute):
    result = _couple(execute)
    np.testing.assert_array_equal(result.support_force, 0)
    np.testing.assert_array_equal(result.support_moment, [[[0, 0, 0], [0, 0, 6]]])


@pytest.mark.simulator
@pytest.mark.compiled
def test_release_rebind(execute):
    from neuron_sim.fem.loads.fem_prescribed_motion import kernel as fem

    program = fem.build(3, 2)
    position = np.arange(9, dtype=np.float32).reshape(1, 3, 3)
    velocity = np.zeros_like(position)
    load = np.ones_like(position)
    for mask, ids, offset in [([True, False, True], [0, 0, 1], 1), (False, -1, np.nan),
                              ([False, True, True], [1, 1, 1], -2), (True, [0, 0, 0], 0)]:
        result = _check(execute, program, [1, 2, 4], position, velocity, load, load, mask, position + offset, ids, .5)
        if mask is False:
            np.testing.assert_array_equal(result.support_force, 0)
            np.testing.assert_array_equal(result.support_moment, 0)
        position, velocity = result.position, result.velocity


@pytest.mark.simulator
@pytest.mark.compiled
def test_fractional_step(execute):
    from neuron_sim.fem.loads.fem_prescribed_motion import kernel as fem

    rng = np.random.default_rng(77)
    position, velocity, internal, external = rng.uniform(-.5, .5, (4, 7, 3, 3)).astype(np.float32)
    _check(execute, fem.build(3, 2), [1.3, 2.7, .9], position, velocity, internal, external,
           [False, True, True], position + .15, [0, 1, 1], .3)


@pytest.mark.simulator
@pytest.mark.compiled
def test_id_only_change(execute):
    from neuron_sim.fem.loads.fem_prescribed_motion import kernel as fem

    program = fem.build(2, 2)
    position = np.array([[[1, 2, 0], [2, 0, 3]]], np.float32)
    zero = np.zeros_like(position)
    load = np.array([[[0, 1, 0], [0, 0, -2]]], np.float32)
    args = 1, position, zero, zero, load, True, position
    first = _check(execute, program, *args, [0, 1], .5)
    second = _check(execute, program, *args, [1, 0], .5)
    for before, after in zip(first[:4], second[:4], strict=True):
        np.testing.assert_array_equal(before, after)
    np.testing.assert_array_equal(first.support_force[:, ::-1], second.support_force)
    np.testing.assert_array_equal(first.support_moment[:, ::-1], second.support_moment)


@pytest.mark.simulator
def test_nki_no_supports():
    from neuron_sim.fem.loads.fem_prescribed_motion import kernel as fem
    from tests.support.kernel_contract_checks import simulator_only

    state = np.ones((7, 2, 3), np.float32)
    with simulator_only():
        result = fem.fem_prescribed_motion(2, state, state, state, state, False, np.nan, -1, 0, .5)
    np.testing.assert_array_equal(result.velocity, 1.5)
    np.testing.assert_array_equal(result.position, 1.75)
    assert result.support_force.shape == result.support_moment.shape == (7, 0, 3)


@pytest.mark.simulator
def test_nki_reversed_cross_rejected(monkeypatch):
    from neuron_sim.fem.loads.fem_prescribed_motion import kernel as fem

    cross = fem.emit_cross
    monkeypatch.setattr(fem, 'emit_cross', lambda cx, arm, force: cross(cx, force, arm))
    with pytest.raises(AssertionError, match='support_moment'):
        _couple(lambda program, *args: program.run(*args))
