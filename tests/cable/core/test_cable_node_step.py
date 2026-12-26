"""Closed-form and independent endpoint checks for cable node integration, then the kernel against the reference.

Kernel part: physical NKI launches, closed forms and current-frame replay, then a two-step cable state replay
through the trn2 compiler simulator.
"""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.cable.core import cable_nodal_force
from neuron_sim.cable.core.cable_node_step import reference as cable_node_step
from neuron_sim.cable.core.cable_node_step import reference as numpy_ref
from neuron_sim.cable.core.cable_node_step.reference import run as reference
from tests.support import compiled as compiled_support


def reference_check(result, position, velocity, active):
    np.testing.assert_array_equal(result.position, position, strict=True)
    np.testing.assert_array_equal(result.velocity, velocity, strict=True)
    np.testing.assert_array_equal(result.active, np.asarray(active), strict=True)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('nnode', [2, 3])
@pytest.mark.parametrize('case', ['free', 'first_fixed', 'both_fixed', 'invalid', 'zero_dt'])
def test_reference_constant_force(dtype, nnode, case):
    position = np.array([[[1, 2, 3], [-2, 0, 4], [5, -1, 0]]], dtype=dtype)[:, :nnode]
    velocity = np.full_like(position, [1, -2, 3])
    force = np.full_like(position, [8, -4, 2])
    fixed = np.zeros(nnode, dtype=bool)
    valid = np.ones((1, nnode), dtype=bool)
    dt = 0.5
    moving = list(range(nnode))
    if case == 'first_fixed':
        fixed[0] = True
        moving = moving[1:]
    elif case == 'both_fixed':
        fixed[[0, -1]] = True
        moving = moving[1:-1]
    elif case == 'invalid':
        valid[0, 1] = False
        moving.remove(1)
    elif case == 'zero_dt':
        dt = 0
        moving = []

    expected_position = position.copy()
    expected_velocity = velocity.copy()
    expected_velocity[:, moving] = np.array([[4.5, -3, 2.5], [2.5, -2, 2], [8.5, -5, 3.5]])[moving]
    expected_position[:, moving] = np.array([[3.25, 0.5, 4.25], [-0.75, -1, 5], [9.25, -3.5, 1.75]])[moving]
    result = cable_node_step.run(position, velocity, force, [1, 0.5, 2][:nnode], [-1, 2, -3], dt, valid, fixed)
    reference_check(result, expected_position, expected_velocity, [[node in moving for node in range(nnode)]])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('nnode', [2, 3])
@pytest.mark.parametrize('speed', [0, 1])
def test_zero_force_translation(dtype, nnode, speed):
    position = np.arange(3 * nnode, dtype=dtype).reshape(1, nnode, 3)
    velocity = np.full_like(position, [4, -1, 2]) * speed
    expected = position + np.array([1, -0.25, 0.5], dtype=dtype) * speed
    result = cable_node_step.run(position, velocity, np.zeros_like(position), 1, 0, 0.25, True, False)
    reference_check(result, expected, velocity, np.ones((1, nnode), dtype=bool))


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_external_acceleration_with_partial_zero_step(dtype):
    position = np.zeros((1, 3, 3), dtype=dtype)
    velocity = np.full_like(position, [1, 2, -1])
    result = cable_node_step.run(
        position, velocity, np.zeros_like(position), [2, 1, 0.25], [0, -4, 2], [0.5, 0, 0.25], True, False
    )
    expected_position = np.array([[[0.5, 0, 0], [0, 0, 0], [0.25, 0.25, -0.125]]], dtype=dtype)
    expected_velocity = np.array([[[1, 0, 0], [1, 2, -1], [1, 1, -0.5]]], dtype=dtype)
    reference_check(result, expected_position, expected_velocity, [[True, False, True]])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('nnode', [2, 3])
def test_internal_momentum(dtype, nnode):
    mass = np.array([2, 4, 1], dtype=dtype)[:nnode, None]
    velocity = np.array([[[1, 3, -2], [-2, 1, 5], [4, -2, 1]]], dtype=dtype)[:, :nnode]
    position = np.zeros_like(velocity)
    force = np.array([[[8, -4, 2], [-8, 4, -2], [0, 0, 0]]], dtype=dtype)[:, :nnode]
    if nnode == 3:
        force[0, 1:] += [[-2, 4, 6], [2, -4, -6]]
    initial = mass * velocity
    result = cable_node_step.run(position, velocity, force, 1 / mass[:, 0], 0, 0.5, True, False)
    final = mass * result.velocity
    np.testing.assert_array_equal(final - initial, force / 2)
    np.testing.assert_array_equal(final.sum(axis=1), initial.sum(axis=1))


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_endpoint_two_step_replay(dtype, nenv):
    edges = np.array([[2, 0], [1, 2]])
    env = np.arange(nenv)[:, None]
    position = np.arange(nenv * 9, dtype=dtype).reshape(nenv, 3, 3) / 8
    velocity = position / 2 - 3
    reference_position = position.astype(np.float64)
    reference_velocity = velocity.astype(np.float64)
    mass = np.array([4, 1, 2], dtype=dtype)
    external = np.zeros_like(position)
    external[:, :, 1] = env - [1, 2, 3]
    for frame in range(2):
        start = np.full_like(position[:, :2], [[2, -4, 1], [8, 1, -3]])
        start[:, :, 0] += env
        end = np.full_like(start, [[-3, 5, 2], [1, 7, -4]])
        if frame:
            start *= -2
            end[:, 1] = 0
        edge_valid = (env + [1, 2] + frame) % 4 != 0
        total = cable_nodal_force.run(edges, start, end, edge_valid, 3).node_force
        valid = (env + [1, 2, 3] + frame) % 5 != 0
        fixed = (env + [3, 4, 5] + frame) % 7 == 0
        dt = np.where((env + frame) % 6 == 3, 0, 0.25 / (frame + 1))
        active = np.zeros((nenv, 3), dtype=bool)
        for batch in range(nenv):
            step = dt[batch, 0]
            for node in range(3):
                if not valid[batch, node] or fixed[batch, node] or not step:
                    continue
                active[batch, node] = True
                impulse = np.zeros(3)
                for edge, (src, dst) in enumerate(edges):
                    if edge_valid[batch, edge] and node in (src, dst):
                        load = start if node == src else end
                        impulse += step * load[batch, edge]
                delta = impulse / mass[node] + step * external[batch, node]
                reference_position[batch, node] += step * reference_velocity[batch, node] + step * delta
                reference_velocity[batch, node] += delta

        inputs = (position, velocity, total)
        snapshots = [value.copy() for value in inputs]
        result = cable_node_step.run(*inputs, 1 / mass, external, dt, valid, fixed)
        reference_check(result, reference_position.astype(dtype), reference_velocity.astype(dtype), active)
        for value, snapshot in zip(inputs, snapshots, strict=True):
            np.testing.assert_array_equal(value, snapshot)
        position, velocity = result.position, result.velocity


def kernel_check(actual, expected):
    np.testing.assert_array_equal(actual.active, expected.active, strict=True)
    for got, want in zip(actual[:2], expected[:2], strict=True):
        assert got.shape == want.shape and got.dtype == want.dtype == np.float32
        np.testing.assert_array_equal(got[~expected.active], want[~expected.active])
        finite = np.isfinite(want)
        np.testing.assert_array_equal(got[~finite], want[~finite])
        reference = want[finite].astype(np.float64)
        ratio = np.abs(got[finite] - reference) / (np.abs(reference) + 1)
        assert np.all(ratio <= 1.9073486e-06)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('dt', [0.5, -0.25, -0.0])
def test_kernel_constant_force(nenv, dt):
    from neuron_sim.cable.core.cable_node_step import kernel as step

    position = np.full((nenv, 2, 3), [1, 2, 3], np.float32)
    velocity = np.full_like(position, [1, -2, 3])
    force = np.full_like(position, [8, -4, 2])
    inputs = (position, velocity, force, [0.5, 2], [1, 2, -3], dt, True, [False, True])
    result = step.run(*inputs)
    kernel_check(result, numpy_ref.run(*inputs))
    speed = np.array([1, -2, 3]) + dt * np.array([5, 0, -2])
    np.testing.assert_array_equal(result.velocity[0, 0], speed)
    np.testing.assert_array_equal(result.position[0, 0], [1, 2, 3] + dt * speed)
    np.testing.assert_array_equal(result.active, np.tile([dt != 0, False], (nenv, 1)))


def sample(nenv):
    rng = np.random.default_rng(105)
    position, velocity, force, external = rng.standard_normal((4, nenv, 4, 3), dtype=np.float32)
    env = np.arange(nenv)[:, None]
    node = np.arange(4)
    valid = (env + node) % 5 != 2
    fixed = (env + node) % 3 == 1
    dt = ((env % 7) - 3).astype(np.float32) / 37
    valid[-1, 0], fixed[-1, 0], dt[-1, 0] = True, False, 0.125
    return position, velocity, force, [0.5, 2, 0, 1 / 3], external, dt, valid, fixed


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [7, 129])
def test_mixed_batches(nenv):
    import nki

    from neuron_sim.cable.core.cable_node_step import kernel as step

    inputs = sample(nenv)
    expected = numpy_ref.run(*inputs)
    with (
        patch.object(nki, 'simulate', wraps=nki.simulate) as simulate,
        patch.object(numpy_ref, 'run', side_effect=AssertionError),
    ):
        result = step.run(*inputs)
    assert simulate.call_count == (nenv + 127) // 128
    assert all(call.args[0] is simulate.call_args.args[0] for call in simulate.call_args_list)
    kernel_check(result, expected)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [7, 129])
def test_release_force_and_freeze_tail(nenv):
    from neuron_sim.cable.core.cable_node_step import kernel as step

    position, velocity, force, inv_mass, _, dt, valid, fixed = sample(nenv)
    first = (position, velocity, force, inv_mass, 0, dt, valid, fixed)
    expected = numpy_ref.run(*first)
    state = step.run(*first)
    kernel_check(state, expected)
    fixed[-1, 0] = True
    second = (np.zeros_like(force), inv_mass, 0, dt, valid, fixed)
    result = step.run(state.position, state.velocity, *second)
    kernel_check(result, numpy_ref.run(expected.position, expected.velocity, *second))
    np.testing.assert_array_equal(np.argwhere(result.active != state.active), [[nenv - 1, 0]])
    np.testing.assert_array_equal(result.velocity, state.velocity)
    np.testing.assert_array_equal(result.position[-1, 0], state.position[-1, 0])


@pytest.mark.simulator
def test_nonfinite_and_per_node_steps():
    from neuron_sim.cable.core.cable_node_step import kernel as step

    position, velocity, force, inv_mass, external, _, _, _ = sample(129)
    force[:, 1:] = [np.nan, np.inf, -np.inf]
    force[128, 0] = [np.nan, np.inf, -np.inf]
    position[0, 1] = [np.inf, -np.inf, np.nan]
    inputs = (position, velocity, force, inv_mass, external, [0.5, 1, 1, 0],
              [True, False, True, True], [False, False, True, False])
    kernel_check(step.run(*inputs), numpy_ref.run(*inputs))


@pytest.mark.compiled
def test_physical_grouped_batch(tmp_path):
    from neuron_sim.cable.core.cable_node_step import kernel as step

    inputs = sample(256)
    kernel = step.build(nnode=4, G=2)
    args = []
    for value, dtype, shape in zip(inputs, kernel.dtypes, kernel.shapes, strict=True):
        host_shape = (256, 4, 3) if shape[-1] == 3 else (256, 4)
        args.append(np.broadcast_to(np.asarray(value, dtype), host_shape).reshape(shape).copy())
    compiler = compiled_support.fresh()
    neff, compiled = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    expected = numpy_ref.run(*inputs)
    for position, velocity, active in (kernel.simulate_batch(*args), compiled):
        np.testing.assert_array_equal(active, expected.active.reshape(128, 2, 4, 1).astype(np.int32), strict=True)
        kernel_check(step.CableNodeStep(position.reshape(256, 4, 3), velocity.reshape(256, 4, 3),
                                        active.reshape(256, 4).astype(bool)), expected)


def _initial(nenv):
    rng = np.random.default_rng(205)
    position, velocity, force, external = rng.standard_normal((4, nenv, 7, 3), dtype=np.float32)
    position[:, 0, 0] = np.arange(nenv, dtype=np.float32)
    velocity[0, 0, 0] = 4
    if nenv > 1:
        velocity[-1, 0, 0] = -4
    mass_inv = rng.uniform(0.2, 1.5, (nenv, 7)).astype(np.float32)
    dt = np.full_like(mass_inv, 0.075)
    valid = np.ones_like(dt, bool)
    fixed = np.zeros_like(valid)
    valid[:, 2] = False
    dt[:, 3] = 0
    fixed[:, 5] = True
    force[:, 2:4] = [np.nan, np.inf, -np.inf]
    force[nenv // 2, 6] = [np.nan, np.inf, -np.inf]
    return position, velocity, force, mass_inv, external, dt, valid, fixed


def _check(actual, expected):
    np.testing.assert_array_equal(actual.active, expected.active.astype(np.int32), strict=True)
    for name in ('velocity', 'position'):
        got, want = getattr(actual, name), getattr(expected, name)
        assert got.shape == want.shape and got.dtype == want.dtype == np.float32
        np.testing.assert_array_equal(got[~expected.active], want[~expected.active])
        finite = np.isfinite(want)
        np.testing.assert_array_equal(got[~finite], want[~finite])
        ratio = np.zeros(want.shape, np.float64)
        ref = want[finite].astype(np.float64)
        ratio[finite] = np.abs(got[finite] - ref) / (np.abs(ref) + 1)
        index = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio[index] <= 16 * np.finfo(np.float32).eps, (name, index, ratio[index])


def _advance(kernel, inputs, folder):
    from tests.support import compiled

    from neuron_sim.cable.core.cable_node_step import kernel as step

    nenv, nnode = inputs[-1].shape
    data = step._CableData(nenv, np.float32, *inputs, np.empty_like(inputs[-1]))
    expected = reference(*inputs)
    chunks = []
    for offset, args in zip(range(0, nenv, 128), kernel.batches(data), strict=True):
        count = min(128, nenv - offset)
        artifacts = folder / str(offset)
        artifacts.mkdir(parents=True)
        neff, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(artifacts),
                                             simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        position, velocity, active = outputs
        assert position.shape == velocity.shape == (128, 1, nnode, 3)
        assert active.shape == (128, 1, nnode, 1)
        batch = step.CableNodeStep(position[:, 0], velocity[:, 0], active[:, 0, :, 0])
        chunks.append(tuple(field[:count] for field in batch))
        for field, first in zip(batch, chunks[0], strict=True):
            np.testing.assert_array_equal(field[count:], np.broadcast_to(first[0], field[count:].shape))
    actual = step.CableNodeStep(*(np.concatenate(parts) for parts in zip(*chunks, strict=True)))
    _check(actual, expected)
    return actual


@pytest.fixture(scope='module', params=[1, 7, 129])
def first_step(request, tmp_path_factory):
    from neuron_sim.cable.core.cable_node_step import kernel as step

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        inputs = _initial(request.param)
        kernel = step.build(nnode=inputs[0].shape[1])
        state = _advance(kernel, inputs, tmp_path_factory.mktemp('first'))
        if request.param > 1:
            assert state.velocity[0, 0, 0] > 0 > state.velocity[-1, 0, 0]
        yield kernel, inputs, state


@pytest.mark.compiled
@pytest.mark.parametrize('change', ['withdraw', 'fixed', 'inv_mass', 'external', 'dt'])
def test_compiled_writeback(first_step, change, tmp_path):
    kernel, inputs, state = first_step
    force, inv_mass, external, dt, valid, fixed = (field.copy() for field in inputs[2:])
    if change == 'withdraw':
        force.fill(0)
    elif change == 'fixed':
        fixed[-1, 0], fixed[-1, 5] = True, False
    elif change == 'inv_mass':
        inv_mass *= 2.5
        inv_mass[:, 1] = 0
    elif change == 'external':
        external[:] = [-1.25, 3.5, -0.75]
    elif change == 'dt':
        dt[:, :2] = [0.125, 0.031]
    second = state.position, state.velocity, force, inv_mass, external, dt, valid, fixed
    result = _advance(kernel, second, tmp_path)
    if change == 'fixed':
        tail = len(fixed) - 1
        np.testing.assert_array_equal(np.argwhere(result.active != state.active), [[tail, 0], [tail, 5]])
    if change == 'dt':
        swapped = result.velocity.copy()
        swapped[-1, [0, 1]] = swapped[-1, [1, 0]]
        wrong = result._replace(velocity=swapped)
    elif change == 'withdraw':
        wrong = reference(state.position, state.velocity, inputs[2], inv_mass, external, dt, valid, fixed)
    elif change == 'external':
        wrong = reference(state.position, state.velocity, force, inv_mass, 0, dt, valid, fixed)
    else:
        return
    with pytest.raises(AssertionError, match='velocity'):
        _check(wrong._replace(active=result.active), reference(*second))
