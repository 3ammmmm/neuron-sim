"""Independent particle sums for the MPM return energy projection.

The kernel cases exercise both physical execution paths against the float32 reference projection.
"""

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.mpm.core.mpm_flip_transfer.reference import mpm_flip_transfer
from neuron_sim.mpm.material.mpm_return_energy_limit.reference import ReturnEnergyLimit, mpm_return_energy_limit
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def reference(velocity, mass, material, updated, budget):
    result = velocity.astype(float)
    center = np.zeros((*budget.shape, 3))
    before, after, initial, final = np.zeros((4, *budget.shape))
    scale = np.ones(budget.shape)
    momentum = np.zeros_like(center)
    for env, phase in np.ndindex(budget.shape):
        members = [slot for slot in range(mass.shape[1]) if updated[env, slot]
                   and mass[env, slot] > 0 and material[env, slot] == phase]
        if not members:
            continue
        total = sum(float(mass[env, slot]) for slot in members)
        for slot in members:
            for axis in range(3):
                speed = float(result[env, slot, axis])
                momentum[env, phase, axis] += float(mass[env, slot]) * speed
                initial[env, phase] += 0.5 * float(mass[env, slot]) * speed**2
        mean = momentum[env, phase] / total
        center[env, phase] = mean
        for slot in members:
            squared = sum((result[env, slot, axis] - mean[axis])**2 for axis in range(3))
            before[env, phase] += 0.5 * float(mass[env, slot]) * squared
        if before[env, phase] > budget[env, phase]:
            scale[env, phase] = math.sqrt(float(budget[env, phase]) / before[env, phase])
            for slot in members:
                result[env, slot] = mean + (result[env, slot] - mean) * scale[env, phase]
        for slot in members:
            speed = result[env, slot]
            weight = 0.5 * float(mass[env, slot])
            final[env, phase] += weight * sum(component**2 for component in speed)
            after[env, phase] += weight * sum((speed[axis] - mean[axis])**2 for axis in range(3))
    return (result, center, before, after, initial, final, before - after, scale, before > budget), momentum


def check(velocity, mass, material, updated, budget):
    expected, momentum = reference(velocity, mass, material, updated, budget)
    actual = mpm_return_energy_limit(velocity, mass, material, updated, budget)
    active = updated & (mass > 0)
    unchanged = ~active
    unchanged[active] = ~actual.limited[np.nonzero(active)[0], material[active]]
    assert actual.velocity[unchanged].tobytes() == velocity[unchanged].tobytes()
    np.testing.assert_array_equal(actual.limited, expected[-1], strict=True)
    committed = np.zeros_like(momentum)
    for env, slot in zip(*np.nonzero(active), strict=True):
        committed[env, material[env, slot]] += float(mass[env, slot]) * actual.velocity[env, slot].astype(float)
    ratios = []
    for value, target in zip((*actual[:-1], committed), (*expected[:-1], momentum), strict=True):
        if value is not committed:
            assert value.dtype == mass.dtype
        assert value.shape == target.shape
        if mass.dtype == np.float64:
            np.testing.assert_array_equal(value, target)
        else:
            bound = 16 * np.finfo(np.float32).eps * (1 + np.abs(target))
            if target is expected[6]:
                bound = 16 * np.finfo(np.float32).eps * (1 + expected[2] + expected[3])
            ratio = np.abs(value.astype(float) - target) / bound
            ratios.append(np.max(ratio, initial=0))
    if ratios:
        near = np.abs(expected[2] - budget) < 16 * np.finfo(np.float32).eps * (1 + budget)
        assert near.sum() <= 0.01 * near.size
    assert max(ratios, default=0) <= 1
    return actual


def batch(dtype, count=1):
    velocity = np.tile(np.array([[7, -1, 6], [-4, 2, 0], [3, -1, 6], [4, -4, 0], [2, 3, 1]], dtype),
                       (count, 1, 1))
    velocity[:, :, 2] += (np.arange(count) % 13)[:, None]
    mass = np.tile(np.array([1, 2, 3, 2, 5], dtype), (count, 1))
    material = np.tile([0, 1, 0, 1, 2], (count, 1))
    budget = np.tile(np.array([1.5, 80, 2, 1], dtype), (count, 1))
    budget[1::2, :2] = [10, 12.5]
    return velocity, mass, material, np.ones_like(mass, bool), budget


@pytest.mark.parametrize('count', [1, 7, 129])
def test_local_groups(dtype, count):
    fields = batch(dtype, count)
    snapshots = [field.copy() for field in fields]
    actual = check(*fields)
    np.testing.assert_array_equal(actual.limited[0], [True, False, False, False])
    np.testing.assert_array_equal(actual.velocity[0, [0, 2], 0], [5.5, 3.5])
    for field, snapshot in zip(fields, snapshots, strict=True):
        np.testing.assert_array_equal(field, snapshot)
    assert not np.shares_memory(actual.velocity, fields[0])


@pytest.mark.parametrize('cap', [0, 1.5, 6, 12])
def test_moving_frame(dtype, cap):
    velocity, mass, material, updated, budget = batch(dtype, 129)
    budget[0, 0] = cap
    shift = np.array([128, -64, 256], dtype)
    original = check(velocity, mass, material, updated, budget)
    moved = check(velocity + shift, mass, material, updated, budget)
    np.testing.assert_array_equal(moved.velocity, original.velocity + shift)
    for name in ('internal_before', 'internal_after', 'removed_energy', 'scale', 'limited'):
        np.testing.assert_array_equal(getattr(moved, name), getattr(original, name))
    assert original.limited[0, 0] == (cap < 6)


@pytest.mark.parametrize('mode', ['opposite', 'translation', 'zero_mass', 'no_response', 'empty'])
def test_degenerate_groups(dtype, mode):
    velocity, mass, material, updated, budget = batch(dtype, 129)
    budget[:, :] = np.arange(len(budget))[:, None]
    if mode == 'opposite':
        velocity[:, 3] = -velocity[:, 1]
    elif mode == 'translation':
        velocity[:] = [8, -4, 1]
    elif mode == 'empty':
        check(velocity[:, :0], mass[:, :0], material[:, :0], updated[:, :0], budget)
        return
    else:
        material[:, :2] = [-1, 99]
        velocity[:, :2] = [[-0., 11, 9], [7, 8, 12]]
        if mode == 'zero_mass':
            mass[:, :2] = 0
        else:
            updated[:, :2] = False
    actual = check(velocity, mass, material, updated, budget)
    np.testing.assert_array_equal(actual.internal_after[0], 0)
    if mode == 'opposite':
        np.testing.assert_array_equal(actual.velocity[0, [1, 3]], 0)
    else:
        assert not actual.limited.any()


def test_two_flip_frames(dtype):
    velocity = np.zeros((1, 2, 3), dtype)
    mass = np.ones((1, 2), dtype)
    valid = np.ones_like(mass, bool)
    nodes = np.array([[[0], [1]]])
    for delta, cap, expected in [([6, 2], 1, [5, 3]), ([1, -1], 9, [6, 2])]:
        grid = np.zeros_like(velocity)
        grid[0, :, 0] = delta
        transfer = mpm_flip_transfer(np.zeros_like(grid), velocity, nodes, np.ones(nodes.shape, dtype), valid,
                                     valid[..., None], ~valid, mass, np.zeros_like(grid), grid, 1, 0.25)
        budget = np.array([[cap]], dtype)
        limited = check(transfer.velocity, mass, np.zeros_like(mass, int), transfer.updated, budget)
        velocity = limited.velocity
        np.testing.assert_array_equal(velocity[0, :, 0], expected)


def test_irrational_scale(dtype):
    velocity = np.array([[[-2, 0, 0], [2, 0, 0]]], dtype)
    mass = np.ones((1, 2), dtype)
    check(velocity, mass, np.zeros_like(mass, int), np.ones_like(mass, bool), np.array([[2]], dtype))


def test_permutation(dtype):
    velocity, mass, material, updated, budget = batch(dtype, 129)
    budget[-1, 1] = 0
    order = [4, 3, 0, 2, 1]
    actual = check(velocity[::-1, order], mass[::-1, order], material[::-1, order], updated[::-1, order], budget[::-1])
    np.testing.assert_array_equal(actual.limited[0], [True, True, False, False])
    assert not actual.limited[-1, 1]


def test_inactive_payload(dtype):
    velocity, mass, material, updated, budget = batch(dtype)
    updated[0, 1] = False
    mass[0, 1] = np.nan
    mass[0, 3] = 0
    velocity[0, [1, 3]] = [np.nan, np.inf, -0.0]
    actual = mpm_return_energy_limit(velocity, mass, material, updated, budget)
    assert actual.velocity[0, [1, 3]].tobytes() == velocity[0, [1, 3]].tobytes()
    assert actual.energy_before[0, 1] == actual.energy_after[0, 1] == 0
    assert actual.scale[0, 1] == 1 and not actual.limited[0, 1]


def test_non_dyadic_float32():
    velocity, mass, material, updated, budget = batch(np.float32, 129)
    random = np.random.default_rng(78)
    velocity[:] = random.uniform(1, 5, velocity.shape)
    mass[:] = random.uniform(0.5, 3, mass.shape)
    budget[:, :2] = random.uniform(0.1, 2, (129, 2))
    check(velocity, mass, material, updated, budget)


@pytest.mark.parametrize('bad', [-1, np.nan, np.inf])
def test_invalid_budget(dtype, bad):
    fields = batch(dtype)
    fields[-1][0, 1] = bad
    with pytest.raises(ValueError, match='budget'):
        mpm_return_energy_limit(*fields)


def scene(case, nenv):
    rng = np.random.default_rng(178)
    mass = rng.uniform(.5, 3, (nenv, 5)).astype(np.float32)
    velocity = rng.uniform(-3, 5, (*mass.shape, 3)).astype(np.float32)
    material = np.tile(np.array([0, 1, 0, 1, 2], np.int32), (nenv, 1))
    updated = np.ones_like(mass, bool)
    budget = np.tile(np.array([.75, 100, 1, 2], np.float32), (nenv, 1))
    if case == 'moving':
        velocity[:] = [[7, 0, 1], [2, -1, 3], [3, 0, 1], [2, 3, 3], [1, 1, 1]]
        velocity += [65536, -32768, 16384]
        mass[:] = [1, 2, 3, 2, 1]
        budget[:, :2] = [1.5, 0]
    elif case == 'shared':
        material[:] = np.arange(nenv)[:, None] % 4
        budget.fill(.375)
    elif case == 'inactive':
        updated[:, 0] = False
        mass[:, 0] = np.nan
        mass[:, 1] = 0
        material[:, :2] = [-1, 999]
        velocity[:, :2] = [np.nan, np.inf, -0.]
        material[:, 4] = 0
    elif case == 'empty':
        updated.fill(False)
        material.fill(-1)
        velocity[..., 1] = -0.
    elif case == 'translation':
        velocity[:] = velocity[:, :1]
        budget.fill(0)
    elif case == 'boundary':
        mass.fill(1)
        velocity[:] = [[-1, 0, 0], [0, 3, 0], [1, 0, 0], [0, -3, 0], [1, 2, 3]]
        budget[:, :2] = [1, 0]
    elif case == 'switch':
        velocity[:, 0, 0] += 8
        velocity[:, 1, 1] -= 10
    elif case == 'tail':
        material[:] = rng.integers(0, 4, mass.shape)
        budget[:] = rng.uniform(.1, 4, budget.shape)
        updated[1::3, 0] = False
        velocity[-1] += [9, -5, 2]
    else:
        raise ValueError(case)
    return dict(velocity=velocity, mass=mass, material=material, updated=updated, budget=budget)


def launch(program, data, level, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    nenv = len(data['mass'])
    chunks = []
    for index, args in enumerate(program.batches(SimpleNamespace(nenv=nenv, **data))):
        if level == 'nki':
            with _testing.simulator_only():
                outputs = program.simulate_batch(*args)
        else:
            from tests.support.compiled import namespace
            compile_trn2 = namespace()['compile_trn2']
            path = folder / str(index)
            path.mkdir(parents=True)
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                neff, outputs = compile_trn2(program.function, *args, artifacts_dir=str(path), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            assert '--target trn2' in (path / 'log-neuron-cc.txt').read_text()
            report = resources(path)
            assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
            assert report['instructions']['Vector'] and report['instructions']['DMA']
        chunks.append(outputs)
    results = []
    for name, parts in zip(program.writes, zip(*chunks, strict=True), strict=True):
        physical = np.concatenate(parts).reshape(-1, *parts[0].shape[2:])
        padding = physical[nenv:]
        np.testing.assert_array_equal(padding, np.broadcast_to(physical[0], padding.shape), strict=True)
        values = physical[:nenv]
        if name not in ('velocity', 'center_velocity'):
            values = values.squeeze(-1)
        if name == 'limited':
            assert values.dtype == np.int32 and np.isin(values, (0, 1)).all()
            values = values.astype(bool)
        results.append(values)
    return ReturnEnergyLimit(*results)


def compare(actual, expected, data):
    unchanged = np.ones_like(data['updated'])
    env, particle = np.nonzero(data['updated'] & (data['mass'] > 0))
    unchanged[env, particle] = ~expected.limited[env, data['material'][env, particle]]
    np.testing.assert_array_equal(actual.velocity[unchanged].view(np.uint32),
                                  data['velocity'][unchanged].view(np.uint32))
    np.testing.assert_array_equal(actual.limited, expected.limited, strict=True)
    np.testing.assert_array_equal(actual.scale[~expected.limited], 1.)
    peak = (0., '', 0)
    for name, got, ref in zip(expected._fields[:-1], actual[:-1], expected[:-1], strict=True):
        assert got.shape == ref.shape and got.dtype == ref.dtype == np.float32, name
        finite = np.isfinite(ref)
        np.testing.assert_array_equal(got[~finite], ref[~finite])
        magnitude = abs(ref.astype(float))
        if name == 'removed_energy':
            magnitude = abs(expected.internal_before.astype(float)) + abs(expected.internal_after)
        bound = 16 * np.finfo(np.float32).eps * (magnitude + 1)
        ratio = np.zeros_like(bound)
        ratio[finite] = abs(got[finite].astype(float) - ref[finite]) / bound[finite]
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, worst, got[worst], ref[worst], ratio.max())
        peak = max(peak, (float(ratio.max()), name, int(worst[0])))


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,nenv', [('moving', 1), ('shared', 7), ('inactive', 7), ('empty', 1),
                                       ('translation', 7), ('boundary', 1), ('switch', 7), ('tail', 129)])
def test_projection(case, nenv, level, tmp_path):
    from neuron_sim.mpm.material.mpm_return_energy_limit import kernel as device
    from neuron_sim.runtime import conv as _conv

    data = scene(case, nenv)
    program = device.build(nparticle=5, nmaterial=4, G=2 if case == 'shared' else 1)
    assert program.writes == ReturnEnergyLimit._fields
    assert 0 < program.sbuf_peak <= _conv.CAPACITY
    for step in range(2 if case == 'switch' else 1):
        expected = mpm_return_energy_limit(**data)
        actual = launch(program, data, level, tmp_path / str(step))
        compare(actual, expected, data)
        if case == 'moving':
            np.testing.assert_array_equal(actual.velocity[0, [0, 2], 0], [65541.5, 65539.5])
            np.testing.assert_array_equal(actual.internal_after[0, :2], [1.5, 0])
        if case == 'switch' and not step:
            assert actual.limited[:, 0].all() and not actual.limited[:, 1].any()
            data['material'][:, [2, 3]] = [1, 0]
            data['budget'][:, :2] = [1000, 0]
        elif case == 'switch':
            assert not actual.limited[:, 0].any() and actual.limited[:, 1].all()


@pytest.mark.simulator
def test_nki_raw_arrays():
    from neuron_sim.mpm.material.mpm_return_energy_limit import kernel as device
    from tests.support import kernel_contract_checks as _testing

    data = scene('boundary', 1)
    empty = {name: value if name == 'budget' else value[:, :0] for name, value in data.items()}
    with _testing.simulator_only():
        actual = device.run(**data)
        no_particles = device.run(**empty)
    compare(actual, mpm_return_energy_limit(**data), data)
    for got, ref in zip(no_particles, mpm_return_energy_limit(**empty), strict=True):
        np.testing.assert_array_equal(got, ref, strict=True)
    data['material'][0, 0] = -1
    with pytest.raises(IndexError):
        device.run(**data)


def _diverged(dtype):
    """Two environments; a responding particle of environment 1 gathered a NaN velocity."""
    velocity, mass, material, updated, budget = batch(dtype, 2)
    velocity[1, 2] = [np.nan, np.inf, 1]
    return velocity, mass, material, updated, budget


def test_a_diverged_environment_is_left_out(dtype):
    velocity, mass, material, updated, budget = _diverged(dtype)
    actual = mpm_return_energy_limit(velocity, mass, material, updated, budget)
    alone = mpm_return_energy_limit(velocity[:1], mass[:1], material[:1], updated[:1], budget[:1])
    for got, ref in zip(actual, alone, strict=True):
        np.testing.assert_array_equal(got[:1], ref, strict=True)
    assert actual.velocity[1].tobytes() == velocity[1].tobytes()
    assert (actual.scale[1] == 1).all() and not actual.limited[1].any()
    for name in ('internal_before', 'internal_after', 'energy_before', 'energy_after', 'removed_energy'):
        assert (getattr(actual, name)[1] == 0).all(), name


@pytest.mark.simulator
def test_nki_leaves_a_diverged_environment_out():
    from neuron_sim.mpm.material.mpm_return_energy_limit import kernel as device
    from tests.support import kernel_contract_checks as _testing

    velocity, mass, material, updated, budget = _diverged(np.float32)
    data = dict(velocity=velocity, mass=mass, material=material.astype(np.int32), updated=updated, budget=budget)
    with _testing.simulator_only():
        actual = device.run(**data)
    expected = mpm_return_energy_limit(**data)
    np.testing.assert_array_equal(actual.velocity[1].view(np.uint32), velocity[1].view(np.uint32))
    np.testing.assert_array_equal(actual.limited, expected.limited, strict=True)
    np.testing.assert_array_equal(actual.scale[1], 1.)
    clean = {name: value[:1] for name, value in data.items()}
    compare(type(actual)(*(field[:1] for field in actual)), mpm_return_energy_limit(**clean), clean)
