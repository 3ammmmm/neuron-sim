"""MPM/PBD attachment constraints: the NumPy reference against analytic values, then both device paths
compared to independently advanced float32 attachment frames.
"""

import inspect
from itertools import count
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.coupling.deformable.mpm_pbd_attachment import reference as attachment
from neuron_sim.coupling.deformable.mpm_pbd_attachment import reference as numpy_ref
from neuron_sim.coupling.deformable.mpm_pbd_attachment import static as schema
from tests.chip.contact.test_broadphase import segment_resources
from tests.support import compiled as compile_support

CASES = ('reorder', 'material', 'node', 'constraint', 'weights', 'compliance', 'missing', 'disabled',
         'exit', 'lost_node', 'fixed_particle', 'fixed_nodes', 'zero', 'shared_particle', 'one_hot',
         'hard', 'revive', 'inactive_nan', 'cold_link', 'other_particle', 'wide_id', 'signed', 'shared_node')


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def reference_scene(dtype, nenv=1):
    def batch(values, kind=dtype):
        return np.repeat(np.array([values], kind), nenv, axis=0)

    return dict(
        timestep=0.5, iterations=1,
        particle_position=batch([[5, 0, 2], [7, 8, 9]]), particle_velocity=batch([[1, 2, 3], [4, 5, 6]]),
        particle_inv_mass=batch([0.5, 1]), particle_valid=batch([True, True], bool), material_id=batch([40, 90], int),
        node_position=batch([[0, 2, 0], [2, 2, 2]]), node_velocity=batch([[1, 0, 2], [0, 1, 0]]),
        node_inv_mass=batch([1, 3]), node_valid=batch([True, True], bool), node_id=batch([10, 20], int),
        constraint_id=batch([99], int), target_id=batch([40], int), bindings=np.array([[0, 1]]),
        weights=batch([[0.5, 0.5]]), compliance=batch([0.125]), constraint_valid=batch([True], bool),
    )


def chain(dtype):
    data = reference_scene(dtype)
    data.update(bindings=np.array([[0], [0]]), weights=np.ones((1, 2, 1), dtype),
                constraint_id=np.array([[7, 8]]), target_id=np.array([[40, 90]]),
                constraint_valid=np.ones((1, 2), bool), compliance=np.zeros((1, 2), dtype))
    data['particle_inv_mass'][:] = 1
    data['particle_position'][:] = [[4, 0, 0], [0, 0, 0]]
    data['node_position'][:] = 0
    return data


def test_ports():
    assert attachment.BINDING is schema.BINDING
    assert schema.STAGES == ()
    assert tuple(inspect.signature(attachment.run).parameters) == schema.BINDING.reads
    assert schema.BINDING.writes == attachment.run(**reference_scene(np.float64))._fields


def test_analytic_balance(dtype):
    data = reference_scene(dtype)
    for value in data.values():
        if isinstance(value, np.ndarray):
            value.flags.writeable = False
    result = attachment.run(**data, warm_start=True)
    for field in result[:-1]:
        if field.dtype.kind == 'f':
            assert field.dtype == dtype
    equal(result.particle_slot, [[0]])
    equal(result.valid, [[True]])
    equal(result.particle_anchor, [[[5, 0, 2]]])
    equal(result.node_anchor, [[[1, 2, 1]]])
    equal(result.particle_response, [[0.5]])
    equal(result.node_response, [[1]])
    equal(result.multiplier, [[[-2, 1, -0.5]]])
    equal(result.particle_correction, [[[-1, 0.5, -0.25], [0, 0, 0]]])
    equal(result.node_correction, [[[1, -0.5, 0.25], [3, -1.5, 0.75]]])
    equal(result.particle_position, [[[4, 0.5, 1.75], [7, 8, 9]]])
    equal(result.node_position, [[[1, 1.5, 0.25], [5, 0.5, 2.75]]])
    equal(result.particle_velocity, [[[-1, 3, 2.5], [4, 5, 6]]])
    equal(result.node_velocity, [[[3, -1, 2.5], [6, -2, 1.5]]])
    particle_dv = result.particle_velocity - data['particle_velocity']
    node_dv = result.node_velocity - data['node_velocity']
    equal(2 * particle_dv[:, 0] + node_dv[:, 0] + node_dv[:, 1] / 3, 0)


@pytest.mark.parametrize(('rounds', 'points', 'center', 'multipliers'), [
    (1, [2, 1], 1, [-2, 1]), (2, [1.5, 1.25], 1.25, [-2.5, 1.25]),
])
def test_joint_sweeps(dtype, rounds, points, center, multipliers):
    data = chain(dtype)
    data['iterations'] = rounds
    result = attachment.run(**data)
    equal(result.particle_position[0, :, 0], points)
    equal(result.node_position[0, :, 0], [center, 0])
    equal(result.multiplier[0, :, 0], multipliers)
    equal(result.node_velocity[0, :, 0], [1 + 2 * center, 0])
    equal(result.particle_velocity[0, :, 0], [1 + 2 * (points[0] - 4), 4 + 2 * points[1]])
    equal(result.node_correction.sum(axis=1) + result.particle_correction.sum(axis=1), 0)


@pytest.mark.parametrize('fixed', ['particle', 'node'])
def test_fixed_support(dtype, fixed):
    data = reference_scene(dtype)
    data[fixed + '_inv_mass'][:] = 0
    data[fixed + '_velocity'][0, 0, 0] = -0.0
    data[fixed + '_position'][0, 0, 1 if fixed == 'particle' else 0] = -0.0
    data['compliance'][:] = 0
    result = attachment.run(**data)
    for field in ('_position', '_velocity'):
        assert getattr(result, fixed + field).tobytes() == data[fixed + field].tobytes()
    equal(result.valid, True)
    equal(result.particle_position[:, 0], result.node_position.mean(axis=1))
    equal(result.multiplier[0, 0], [-4, 2, -1] if fixed == 'particle' else [-8, 4, -2])
    if fixed == 'node':
        equal(result.particle_velocity[0, 0], [-7, 6, 1])
    else:
        equal(result.node_velocity[0], [[5, -2, 3], [12, -5, 3]])


def test_shared_material_and_partial_support(dtype):
    data = chain(dtype)
    data['target_id'][:] = 40
    data['bindings'][1] = 1
    data['node_inv_mass'][0, 1] = 0
    result = attachment.run(**data)
    equal(result.multiplier[0, :, 0], [-2, -2])
    equal(result.particle_velocity[0, :, 0], [-7, 4])
    equal(result.node_velocity[0, :, 0], [5, 0])
    equal(result.node_response, [[1, 0]])


@pytest.mark.parametrize('event', ['exit', 'replacement', 'disabled', 'missing_node', 'fixed', 'zero_rounds'])
def test_history_break(dtype, event):
    data = reference_scene(dtype)
    first = attachment.run(**data)
    if event == 'exit':
        data['particle_valid'][0, 0] = False
        data['particle_position'][0, 0] = np.nan
    elif event == 'replacement':
        data['material_id'][0, 0] = 777
    elif event == 'disabled':
        data['constraint_valid'][:] = False
        data['weights'][:] = np.nan
    elif event == 'missing_node':
        data['node_valid'][0, 1] = False
        data['node_inv_mass'][0, 1] = np.nan
    elif event == 'fixed':
        data['particle_inv_mass'][:] = data['node_inv_mass'][:] = 0
    else:
        data['iterations'] = 0
    result = attachment.run(**data, history=first.history, warm_start=True)
    equal(result.claimed_slot, -1)
    equal(result.valid, False)
    equal(result.history.valid, False)
    equal(result.multiplier, 0)
    equal(result.initial_multiplier, 0)
    equal(result.particle_correction, 0)
    equal(result.node_correction, 0)
    for field in ('particle_position', 'particle_velocity', 'node_position', 'node_velocity'):
        equal(getattr(result, field), data[field])
    restored = attachment.run(**reference_scene(dtype), history=result.history, warm_start=True)
    equal(restored.claimed_slot, -1)
    equal(restored.multiplier, [[[-2, 1, -0.5]]])


@pytest.mark.parametrize('change', ['material', 'node', 'weight', 'link', 'compliance'])
def test_changed_binding_starts_cold(dtype, change):
    data = reference_scene(dtype)
    old = attachment.run(**data).history
    if change == 'material':
        data['material_id'][0, 0] = data['target_id'][0, 0] = 41
    elif change == 'node':
        data['node_id'][0, 1] = 23
    elif change == 'weight':
        data['weights'][:] = [0.25, 0.75]
    elif change == 'link':
        data['constraint_id'][:] = 17
    else:
        data['compliance'][:] = 0
    result = attachment.run(**data, history=old, warm_start=True)
    equal(result.valid, True)
    equal(result.claimed_slot, -1)
    equal(result.initial_multiplier, 0)


def test_two_steps_and_reordering(dtype):
    data = reference_scene(dtype)
    first = attachment.run(**data)
    for field in ('particle_position', 'particle_velocity', 'node_position', 'node_velocity'):
        data[field] = getattr(first, field)[:, ::-1]
    for field in ('particle_inv_mass', 'material_id', 'node_inv_mass', 'node_id'):
        data[field] = data[field][:, ::-1]
    second = attachment.run(**data, history=first.history, warm_start=True)
    equal(second.particle_slot, [[1]])
    equal(second.claimed_slot, [[0]])
    equal(second.initial_multiplier, [[[-2, 1, -0.5]]])
    equal(second.multiplier, [[[-0.5, 0.25, -0.125]]])
    equal(second.particle_position[0, 1], [3.75, 0.625, 1.6875])
    equal(second.particle_velocity[0, 1], [-1.5, 3.25, 2.375])
    equal(second.node_velocity[0], [[7.5, -2.75, 1.875], [3.5, -1.25, 2.625]])


def test_link_reorder_and_step_scaling(dtype):
    data = chain(dtype)
    old = attachment.run(**data).history
    data['timestep'] = 0.25
    for field in ('target_id', 'constraint_id'):
        data[field] = data[field][:, ::-1]
    cold = attachment.run(**data, history=old)
    warm = attachment.run(**data, history=old, warm_start=True)
    equal(cold.claimed_slot, -1)
    equal(cold.multiplier[0, :, 0], [0, -2])
    equal(warm.claimed_slot, [[1, 0]])
    equal(warm.initial_multiplier[0, :, 0], [0.25, -0.5])
    equal(warm.multiplier[0, :, 0], [0.25, -2.125])
    equal(warm.node_position[0, 0], [1.875, 0, 0])
    equal(warm.node_velocity[0, 0], [8.5, 0, 2])
    equal(old.multiplier[0, :, 0], [-2, 1])


def test_unequal_weights_float32(record_property):
    data = reference_scene(np.float32)
    data['weights'][:] = [0.25, 0.75]
    result = attachment.run(**data)
    equal(result.node_anchor, [[[1.5, 2, 1.5]]])
    equal(result.node_response, [[1.75]])
    impulse = np.array([-14, 8, -2]) / 11
    particle_dx = np.array([impulse / 2, np.zeros(3)])
    node_dx = np.array([-impulse / 4, -9 * impulse / 4])
    expected = {
        'multiplier': impulse[None], 'particle_correction': particle_dx, 'node_correction': node_dx,
        'particle_position': [[5, 0, 2], [7, 8, 9]] + particle_dx,
        'node_position': [[0, 2, 0], [2, 2, 2]] + node_dx,
        'particle_velocity': [[1, 2, 3], [4, 5, 6]] + 2 * particle_dx,
        'node_velocity': [[1, 0, 2], [0, 1, 0]] + 2 * node_dx,
    }
    ratios = []
    for field, reference in expected.items():
        error = abs(getattr(result, field)[0].astype(np.float64) - reference)
        ratios.append(np.max(error / ((abs(reference) + 1) * 16 * np.finfo(np.float32).eps)))
    record_property('max_budget_ratio', float(max(ratios)))
    assert max(ratios) <= 1


def test_mixed_tail(dtype):
    data = reference_scene(dtype, 129)
    rows = np.arange(129)
    data['particle_position'][:, 0, 0] = 1 + rows
    data['constraint_valid'][1::4] = False
    data['material_id'][2::4, 0] = 87
    data['particle_inv_mass'][3::4] = 0
    data['node_inv_mass'][3::4] = 0
    result = attachment.run(**data)
    active = rows % 4 == 0
    equal(result.valid[:, 0], active)
    expected = np.zeros((129, 3))
    expected[active] = np.column_stack((-rows[active] / 2, np.ones(33), np.full(33, -0.5)))
    equal(result.multiplier[:, 0], expected)
    equal(result.particle_velocity[:, 0], expected + [1, 2, 3])
    equal(result.node_velocity[:, 1], [0, 1, 0] - 3 * expected)
    equal(result.node_position[:, 0], [0, 2, 0] - 0.5 * expected)
    equal(result.particle_position[:, 0], data['particle_position'][:, 0] + 0.5 * expected)
    data['constraint_valid'][:] = True
    second = attachment.run(**data, history=result.history, warm_start=True)
    equal(second.claimed_slot[:, 0], np.where(active, 0, -1))
    equal(second.initial_multiplier[:, 0], expected)
    equal(second.valid[:, 0], rows % 4 < 2)


@pytest.mark.parametrize('nenv', [0, 7])
def test_reference_empty_particles(dtype, nenv):
    data = reference_scene(dtype, nenv)
    for field in ('particle_position', 'particle_velocity', 'particle_inv_mass', 'particle_valid', 'material_id'):
        data[field] = data[field][:, :0]
    result = attachment.run(**data)
    equal(result.particle_slot, np.full((nenv, 1), -1))
    equal(result.valid, np.zeros((nenv, 1), bool))
    equal(result.node_position, data['node_position'])
    equal(result.node_velocity, data['node_velocity'])
    assert result.particle_velocity.shape == (nenv, 0, 3)


def test_float32_actual_displacement():
    data = reference_scene(np.float32)
    data['particle_position'][0, 0, 0] = 2**24
    data['node_position'][0, :, 0] = 2**24 - 2
    result = attachment.run(**data)
    assert result.multiplier[0, 0, 0] == -1
    assert result.particle_correction[0, 0, 0] == 0
    assert result.particle_velocity[0, 0, 0] == 1
    equal(result.node_velocity[0, :, 0], [1, 4])


@pytest.mark.parametrize('field', ['material_id', 'node_id', 'constraint_id', 'weights', 'bindings', 'compliance'])
def test_invalid_input(field):
    data = chain(np.float64) if field == 'constraint_id' else reference_scene(np.float64)
    data[field][:] = -1
    with pytest.raises(ValueError):
        attachment.run(**data)


@pytest.fixture(scope='module', params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, tmp_path_factory):
    from nki import _config

    from neuron_sim.coupling.deformable.mpm_pbd_attachment import kernel as device
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    folders = count()
    root = tmp_path_factory.mktemp('attachment')

    def execute(data, group=1):
        kernel = device.build(data['bindings'], data['particle_valid'].shape[1], data['node_valid'].shape[1],
                              data['iterations'], group)
        assert device.BINDING is numpy_ref.BINDING and kernel.writes == numpy_ref.Result._fields
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        if not len(data['particle_valid']):
            with patch.object(kernel, 'simulate_batch', side_effect=AssertionError):
                return kernel.simulate(data)
        if request.param == 'nki':
            with _testing.simulator_only(), patch.object(numpy_ref, 'run', side_effect=AssertionError):
                return kernel.simulate(data)

        def compiled(*batch):
            folder = root / str(next(folders))
            folder.mkdir()
            compiler = compile_support.namespace()['compile_trn2']
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                neff, outputs = compiler(kernel.function, *batch, artifacts_dir=str(folder), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            report = segment_resources(folder)
            assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
            assert report['instructions']['DMA'] == kernel.instructions['DMA']
            return outputs

        with (patch.object(kernel, 'simulate_batch', compiled),
              patch.object(numpy_ref, 'run', side_effect=AssertionError)):
            return kernel.simulate(data)

    return execute


def kernel_scene(envs):
    rng = np.random.default_rng(171 + envs)

    def batch(values, dtype=np.float32):
        return np.repeat(np.array(values, dtype)[None], envs, axis=0)

    def vectors():
        return rng.uniform(-1, 1, (envs, 3, 3)).astype(np.float32)

    base = 2**59 + 21
    data = dict(timestep=np.float32(.5), particle_position=vectors(), particle_velocity=vectors(),
                particle_inv_mass=batch([.5, 1, .75]), particle_valid=batch([1, 1, 1], bool),
                material_id=batch([base, base + 1, -17], np.int64), node_position=vectors(), node_velocity=vectors(),
                node_inv_mass=batch([.75, 1, 1.25]), node_valid=batch([1, 1, 1], bool),
                node_id=batch([base + 2, -5, base], np.int64), constraint_id=batch([base, base + 1], np.int64),
                target_id=batch([base, base + 1], np.int64), bindings=np.array([[0, 1], [1, 2]], np.int32),
                weights=batch([[.25, .75], [.5, .5]]), compliance=batch([.0625, .125]),
                constraint_valid=batch([1, 1], bool), iterations=3)
    for env in range(envs):
        case = CASES[env % len(CASES)]
        if case == 'fixed_particle':
            data['particle_inv_mass'][env] = 0
        elif case == 'fixed_nodes':
            data['node_inv_mass'][env] = 0
        elif case == 'zero':
            data['particle_inv_mass'][env] = data['node_inv_mass'][env] = 0
        elif case == 'shared_particle':
            data['target_id'][env, 1] = base
        elif case == 'one_hot':
            data['weights'][env] = [[0, 1], [1, 0]]
        elif case == 'hard':
            data['compliance'][env] = 0
        elif case == 'revive':
            data['node_valid'][env, 1] = False
        elif case == 'cold_link':
            data['constraint_valid'][env, 1] = False
        elif case == 'signed':
            data['target_id'][env, 0] = -17
        elif case == 'wide_id':
            data['node_id'][env] = [base + 1, base, -2**63]
    return data


def advance(data, result):
    second = dict(data, timestep=np.float32(.625), history=result.history, warm_start=True)
    for name in ('particle_position', 'particle_velocity', 'node_position', 'node_velocity'):
        second[name] = getattr(result, name)[:, ::-1].copy()
    for name in ('particle_inv_mass', 'particle_valid', 'material_id', 'node_inv_mass', 'node_valid', 'node_id',
                 'constraint_valid', 'constraint_id', 'target_id', 'compliance'):
        second[name] = data[name][:, ::-1].copy()
    second['weights'] = data['weights'][:, ::-1, ::-1].copy()
    for env in range(len(second['target_id'])):
        case = CASES[env % len(CASES)]
        if case == 'material':
            second['material_id'][env, 1] = second['target_id'][env, 0] = 2**59 + 23
        elif case == 'node':
            second['node_id'][env, 1] += 1
        elif case == 'constraint':
            second['constraint_id'][env, 0] += 1
        elif case == 'weights':
            second['weights'][env, 0] = [.375, .625]
        elif case == 'compliance':
            second['compliance'][env, 0] += .03125
        elif case == 'missing':
            second['target_id'][env, 0] = 77
        elif case == 'disabled':
            second['constraint_valid'][env] = False
        elif case == 'exit':
            second['particle_valid'][env, 1] = False
            second['particle_position'][env, 1] = np.nan
        elif case == 'lost_node':
            second['node_valid'][env, 1] = False
            second['node_position'][env, 1] = np.nan
        elif case == 'revive':
            second['node_valid'][env] = True
        elif case == 'inactive_nan':
            second['constraint_valid'][env, 0] = False
            second['weights'][env, 0] = second['compliance'][env, 0] = np.nan
        elif case == 'cold_link':
            second['constraint_valid'][env] = True
        elif case == 'other_particle':
            second['target_id'][env, 0] = -17
    return second


def check(data, actual, expected, rows):
    worst = (0., '', 0)
    for block, reference in ((actual, expected), (actual.history, expected.history)):
        for name in reference._fields:
            if name == 'history':
                continue
            got, want = (np.asarray(getattr(obj, name)) for obj in (block, reference))
            assert got.shape == want.shape and got.dtype == want.dtype, name
            if not want.ndim:
                np.testing.assert_array_equal(got, want)
                continue
            got, want = got[rows], want[rows]
            if want.dtype != np.float32 or name in ('weights', 'compliance'):
                np.testing.assert_array_equal(got, want, err_msg=name)
                continue
            finite = np.isfinite(want)
            np.testing.assert_array_equal(got[~finite], want[~finite], err_msg=name)
            target = want.astype(float)
            ratio = np.zeros_like(target)
            bound = 16 * np.finfo(np.float32).eps * (1 + abs(target[finite]))
            ratio[finite] = abs(got[finite] - target[finite]) / bound
            worst = max(worst, (float(ratio.max(initial=0)), name,
                                int(rows[np.unravel_index(ratio.argmax(), ratio.shape)[0]]) if ratio.size else 0))
            assert np.isfinite(ratio).all() and worst[0] <= 1, worst
            if name.endswith(('position', 'velocity', 'correction')):
                side = name.split('_')[0]
                fixed = ~data[side + '_valid'][rows] | (data[side + '_inv_mass'][rows] == 0)
                fixed |= ~expected.valid[rows].any(axis=1)[:, None]
                unchanged = want if name.endswith('correction') else data[name][rows]
                np.testing.assert_array_equal(got[fixed].view(np.uint32), unchanged[fixed].view(np.uint32))
            elif name.endswith('multiplier'):
                inactive = ~expected.valid[rows]
                np.testing.assert_array_equal(got[inactive].view(np.uint32), want[inactive].view(np.uint32))


@pytest.fixture(scope='module')
def frames(launch):
    data = kernel_scene(129)
    first, reference = launch(data), numpy_ref.run(**data)
    second = advance(data, first)
    independent = advance(data, reference)
    actual = launch(second)
    return ((data, first, reference), (second, actual, numpy_ref.run(**second)),
            (second, actual, numpy_ref.run(**independent)))


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_two_frames(frames, case):
    rows = np.arange(CASES.index(case), 129, len(CASES))
    for data, actual, expected in frames:
        check(data, actual, expected, rows)
    if case == 'reorder':
        np.testing.assert_array_equal(frames[1][1].claimed_slot[rows], np.tile([1, 0], (len(rows), 1)))
        assert np.any(frames[1][1].initial_multiplier[rows])
    if case in ('material', 'constraint', 'weights', 'compliance', 'other_particle'):
        np.testing.assert_array_equal(frames[1][1].claimed_slot[rows, 0], -1)


@pytest.mark.simulator
@pytest.mark.parametrize('envs,iterations,group', [(1, 1, 1), (7, 0, 2), (9, 2, 1)])
def test_topology(launch, envs, iterations, group):
    data = kernel_scene(envs)
    data['iterations'] = iterations
    if envs == 9:
        data['bindings'] = np.array([[0, 2, 1], [2, 0, 1]], np.int32)
        data['weights'] = np.tile(np.array([.25, .625, .125], np.float32), (envs, 2, 1))
    check(data, launch(data, group), numpy_ref.run(**data), np.arange(envs))


@pytest.mark.simulator
@pytest.mark.parametrize('envs', [0, 7])
def test_kernel_empty_particles(launch, envs):
    data = kernel_scene(envs)
    for name in ('particle_position', 'particle_velocity', 'particle_inv_mass', 'particle_valid', 'material_id'):
        data[name] = data[name][:, :0]
    check(data, launch(data), numpy_ref.run(**data), np.arange(envs))


@pytest.mark.simulator
def test_rounded_displacement(launch):
    data = kernel_scene(1)
    data['iterations'] = 1
    data['constraint_valid'][0, 1] = False
    data['weights'][0, 0] = [.5, .5]
    data['node_inv_mass'][0, :2] = [1, 3]
    data['particle_position'][0, 0, 0] = 2**24
    data['node_position'][0, :, 0] = 2**24 - 2
    data['compliance'][0, 0] = .125
    result = launch(data)
    check(data, result, numpy_ref.run(**data), np.arange(1))
    assert result.particle_correction[0, 0, 0] == 0
    assert result.particle_velocity[0, 0, 0] == data['particle_velocity'][0, 0, 0]
    np.testing.assert_array_equal(result.node_correction[0, :2, 0], [0, 2])


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ['stale', 'one_round', 'no_particle', 'no_node'])
def test_detect_fault(launch, fault):
    from neuron_sim.coupling.deformable.mpm_pbd_attachment import kernel as device

    data = kernel_scene(3)
    if fault == 'stale':
        data = advance(data, numpy_ref.run(**data))
    expected = numpy_ref.run(**data)
    equal, emit, put = device._equal, device.emit, device._put

    def bad_equal(cx, left, right):
        if right.slot == cx.fields['old_target_id'].slot:
            return equal(cx, left.cols(1, 2), right.cols(1, 2))
        return equal(cx, left, right)

    def omit(cx, dest, value, mask):
        if dest.slot == cx.fields[fault.removeprefix('no_') + '_position'].slot:
            return dest
        return put(cx, dest, value, mask)

    if fault == 'stale':
        mutation = patch.object(device, '_equal', bad_equal)
    elif fault == 'one_round':
        mutation = patch.object(device, 'emit', lambda cx, nodes, rounds: emit(cx, nodes, 1))
    else:
        mutation = patch.object(device, '_put', omit)
    with mutation:
        wrong = launch(data)
    with pytest.raises(AssertionError):
        check(data, wrong, expected, np.arange(3))
