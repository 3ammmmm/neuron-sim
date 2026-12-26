"""Independent reduced clocks, Maxwell energy drops and nodal virtual work.

Independent float32 trajectories for both NKI execution paths.
"""

import math
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.mpm.material.mpm_viscoelastic_history import reference as mpm_viscoelastic_history
from neuron_sim.mpm.thermal.mpm_thermo_relaxation.reference import run
from neuron_sim.mpm.thermal.mpm_thermo_relaxation import reference


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def scene(dtype, environments=1, particles=1, branches=1):
    shape = (environments, particles)
    return dict(deformation_gradient=np.broadcast_to(np.diag([1.5, 1, 1]), (*shape, 3, 3)).astype(dtype),
                internal_strain=np.zeros((*shape, branches, 3, 3), dtype), material=np.zeros(shape, np.int32),
                reference_volume=np.full(shape, 0.5, dtype), lame_lambda=2, shear_modulus=1,
                branch_modulus=4, relaxation_time=1, temperature=np.full(shape, 30, dtype),
                temperature_knots=[10, 20, 30, 50], shift_factors=[4, 2, 1, 0.5], dt=dtype(math.log(2)),
                particle_valid=np.ones(shape, bool), neighbor_valid=np.ones((*shape, 3), bool),
                weight_gradient=np.broadcast_to([[-1, -1, 0], [1, 0, 0], [0, 1, 0]], (*shape, 3, 3)).astype(dtype),
                node_index=np.broadcast_to([0, 1, 2], (*shape, 3)).astype(np.int32), nnode=4)


@pytest.mark.parametrize('step', [0, 0.13, 2])
def test_reference_temperature(dtype, step):
    data = scene(dtype, 7)
    data['dt'] = dtype(step)
    data['deformation_gradient'][:, 0, 1, 0] = np.arange(7) / 16
    data['internal_strain'][..., 2, 2] = 0.25
    for _ in range(3):
        before = data['internal_strain'].copy()
        legacy = {key: value for key, value in data.items() if key not in
                  ('temperature', 'temperature_knots', 'shift_factors')}
        legacy['internal_strain'] = before[:, :, 0]
        expected = mpm_viscoelastic_history.run(**legacy)
        result = run(**data)
        np.testing.assert_array_equal(data['internal_strain'], before, strict=True)
        for name, target in expected._asdict().items():
            if name == 'internal_strain':
                target = target[:, :, None]
            np.testing.assert_array_equal(getattr(result, name), target, strict=True)
        if not step:
            np.testing.assert_array_equal(result.dissipation, 0)
            np.testing.assert_array_equal(result.internal_strain, before, strict=True)
        data['internal_strain'] = result.internal_strain


@pytest.mark.parametrize('reverse', [False, True])
def test_shifted_hold(dtype, reverse):
    data = scene(dtype)
    path = [(-20, 4), (10, 4), (15, 3), (20, 2), (25, 1.5), (30, 1), (40, 0.75), (50, 0.5), (80, 0.5)]
    if reverse:
        path.reverse()
    data['relaxation_time'] = dtype(1 / math.log(2))
    data['reduced_time'] = dtype(0.25)
    elapsed = 0
    strain = 5 / 8
    for frame, (temperature, factor) in enumerate(path):
        data['temperature'].fill(temperature)
        data['dt'] = dtype(factor * (1 + frame % 2))
        previous = strain * 2.0 ** -elapsed
        elapsed += float(data['dt']) / factor
        gap = strain * 2.0 ** -elapsed
        result = run(**data)
        axial = 4 * strain + 8 * gap
        np.testing.assert_array_equal(result.valid, True)
        np.testing.assert_array_equal(result.shift_factor, factor)
        np.testing.assert_array_equal(result.reduced_dt, 1 + frame % 2)
        np.testing.assert_array_equal(result.reduced_time, 0.25 + elapsed)
        np.testing.assert_array_equal(result.internal_strain[0, 0, 0], np.diag([strain - gap, 0, 0]))
        np.testing.assert_array_equal(result.second_piola[0, 0], np.diag([axial, 2 * strain, 2 * strain]))
        np.testing.assert_array_equal(result.dissipation, 2 * (previous**2 - gap**2))
        np.testing.assert_array_equal(result.grid_force[0, 1], [-1.125 * axial, 0, 0])
        data.update(internal_strain=result.internal_strain, reduced_time=result.reduced_time)


@pytest.mark.parametrize('environments', [1, 7, 129])
def test_parallel_branches_and_shared_grid(dtype, environments):
    data = scene(dtype, environments, 2, 2)
    data['material'][:, 1] = 1
    data['node_index'][:, :, 2] = 1
    data['reference_volume'][:, 1] = 0.25
    data['deformation_gradient'][:, 1] = [[1, 0.5, 0], [0, 1, 0], [0, 0, 1]]
    data['internal_strain'][:, :, 1, 2, 2] = 0.125
    data['temperature'][:] = [15, 40]
    data.update(shift_factors=[[3, 1, 2, 4], [2, 4, 0.5, 1.5]], branch_modulus=[[2, 3], [4, 1]],
                relaxation_time=[[1, 0.5], [2, 1]],
                dt=((1 + np.arange(environments) % 2) * 2 * math.log(2)).astype(dtype))
    result = run(**data)
    for field in result[:-1]:
        assert field.dtype == dtype
    np.testing.assert_array_equal(result.valid, np.ones((environments, 2), bool), strict=True)
    grid = np.zeros((environments, 4, 3))
    for env in range(environments):
        for particle, shift in enumerate([2, 1]):
            gradient = data['deformation_gradient'][env, particle].astype(float)
            strain = (np.diag([0.625, 0, 0]) if particle == 0 else
                      np.array([[0, 0.25, 0], [0.25, 0.125, 0], [0, 0, 0]]))
            volume = float(data['reference_volume'][env, particle])
            stress = 2 * (strain + strain.trace() * np.eye(3))
            energy = 0
            for index, modulus in enumerate(data['branch_modulus'][particle]):
                initial = strain - data['internal_strain'][env, particle, index]
                remaining = initial * 2.0 ** (-(1 + env % 2) * (index + 1))
                np.testing.assert_array_equal(result.internal_strain[env, particle, index], strain - remaining)
                energy += modulus * volume * np.sum(initial**2 - remaining**2)
                stress += 2 * modulus * remaining
            np.testing.assert_array_equal(result.shift_factor[env, particle], shift)
            np.testing.assert_array_equal(result.strain[env, particle], strain)
            np.testing.assert_array_equal(result.second_piola[env, particle], stress)
            np.testing.assert_array_equal(result.kirchhoff[env, particle], gradient @ stress @ gradient.T)
            np.testing.assert_array_equal(result.dissipation[env, particle], energy)
            for slot, direction in enumerate(data['weight_gradient'][env, particle]):
                pullback = gradient.T @ direction
                force = -volume * np.array([np.sum(stress * np.outer(row, pullback)) for row in gradient])
                np.testing.assert_array_equal(result.slot_force[env, particle, slot], force)
                grid[env, data['node_index'][env, particle, slot]] += force
    np.testing.assert_array_equal(result.grid_force, grid)


@pytest.mark.parametrize('field,bad', [
    ('shift_factors', [1, 0, 1, 1]), ('shift_factors', [1, 1, 1, np.inf]),
    ('temperature_knots', [1, 2, 2, 3]), ('temperature_knots', [1, 2, np.nan, 4]),
    ('relaxation_time', [1, -1]), ('branch_modulus', [np.nan, 1]),
])
def test_bad_material_is_local(dtype, field, bad):
    data = scene(dtype, particles=2, branches=2)
    data[field] = [np.broadcast_to(data[field], len(bad)), bad]
    data['material'][0, 1] = 1
    data['internal_strain'].fill(0.125)
    data['node_index'][0, 1] = -1
    data['reduced_time'] = dtype(3)
    result = run(**data)
    np.testing.assert_array_equal(result.valid, [[True, False]])
    np.testing.assert_array_equal(result.internal_strain[0, 1], 0.125)
    np.testing.assert_array_equal(result.reduced_time[0, 1], 3)
    for name in ('strain', 'second_piola', 'kirchhoff', 'dissipation', 'shift_factor', 'reduced_dt', 'slot_force'):
        np.testing.assert_array_equal(getattr(result, name)[0, 1], 0)
    np.testing.assert_array_equal(result.grid_force[0, :3], result.slot_force[0, 0])


def test_failed_particles_and_disabled_branch(dtype):
    data = scene(dtype, particles=10, branches=2)
    data.update(branch_modulus=[4, 0], relaxation_time=[1, np.nan], reduced_time=2)
    data['internal_strain'][:, :, 1] = np.nan
    data['material'][0, :2] = [-1, 1]
    data['temperature'][0, 2] = np.nan
    data['reference_volume'][0, 3] = 0
    data['particle_valid'][0, 4] = False
    data['deformation_gradient'][0, 5:8, 0, 0] = [-1, 0, np.inf]
    data['internal_strain'][0, 8, 0] = np.nan
    data['neighbor_valid'][:] = False
    data['node_index'][:] = -1
    with np.errstate(all='raise'):
        result = run(**data)
    np.testing.assert_array_equal(result.valid, [[False] * 9 + [True]])
    np.testing.assert_array_equal(result.internal_strain[:, :9], data['internal_strain'][:, :9], strict=True)
    np.testing.assert_array_equal(result.reduced_time[:, :9], 2)
    np.testing.assert_array_equal(result.internal_strain[0, 9, 1], np.nan)
    np.testing.assert_array_equal(result.internal_strain[0, 9, 0, 0, 0], 0.3125)
    np.testing.assert_array_equal(result.grid_force, 0)


def test_nonzero_slot_only(dtype):
    data = scene(dtype)
    data['node_index'][0, 0] = [0, 4, -1]
    data['neighbor_valid'][0, 0, 1] = False
    data['weight_gradient'][0, 0, 2] = 0
    result = run(**data)
    np.testing.assert_array_equal(result.slot_force[0, 0, 1:], 0)
    np.testing.assert_array_equal(result.grid_force[0, 0], [5.625, 0.625, 0])
    data['neighbor_valid'][0, 0, 1] = True
    with pytest.raises(IndexError):
        run(**data)


def test_reload_after_unloading(dtype):
    data = scene(dtype, branches=2)
    data.update(relaxation_time=[1, 0.5], branch_modulus=[1, 2])
    slow = fast = 0
    for stretch, temperature, factor in [(1.5, 20, 2), (1, 30, 1), (0.5, 50, 0.5), (1.5, 10, 4)]:
        data['deformation_gradient'][0, 0, 0, 0] = stretch
        data.update(temperature=temperature, dt=dtype(factor * math.log(2)))
        result = run(**data)
        strain = (stretch**2 - 1) / 2
        loss = 0.375 * (strain - slow)**2 + 0.9375 * (strain - fast)**2
        slow = (slow + strain) / 2
        fast = (fast + 3 * strain) / 4
        axial = 4 * strain + 2 * (strain - slow) + 4 * (strain - fast)
        np.testing.assert_array_equal(result.internal_strain[0, 0, :, 0, 0], [slow, fast])
        np.testing.assert_array_equal(result.dissipation, loss)
        np.testing.assert_array_equal(result.grid_force[0, 1], [-0.5 * stretch**2 * axial, 0, 0])
        data['internal_strain'] = result.internal_strain


def test_mixed_step_validity(dtype):
    data = scene(dtype, 5)
    data.update(dt=np.array([0, -1, np.nan, np.inf, math.log(2)], dtype), reduced_time=1)
    data['internal_strain'].fill(0.25)
    result = run(**data)
    np.testing.assert_array_equal(result.valid[:, 0], [True, False, False, False, True])
    np.testing.assert_array_equal(result.internal_strain[:4], 0.25)
    np.testing.assert_array_equal(result.reduced_time[:4], 1)
    np.testing.assert_array_equal(result.dissipation[:4], 0)
    np.testing.assert_array_equal(result.second_piola[1:4], 0)
    np.testing.assert_array_equal(result.second_piola[0, 0, 0, 0], 5.5)
    np.testing.assert_array_equal(result.internal_strain[4, 0, 0, 0, 0], 0.4375)


def test_float32_irregular_clock():
    data = scene(np.float32, 129)
    random = np.random.default_rng(71)
    data.update(relaxation_time=np.float32(1.37), shift_factors=np.array([3.1, 1.42, 0.91, 0.37], np.float32))
    clock = np.zeros(129)
    peak = 0
    for _ in range(6):
        data['temperature'] = random.uniform(7, 55, (129, 1)).astype(np.float32)
        data['dt'] = random.uniform(0, 0.35, 129).astype(np.float32)
        result = run(**data)
        factor = np.interp(data['temperature'][:, 0].astype(float), data['temperature_knots'], data['shift_factors'])
        duration = data['dt'].astype(float) / factor
        previous = 0.625 * np.exp(-clock / float(data['relaxation_time']))
        clock += duration
        gap = 0.625 * np.exp(-clock / float(data['relaxation_time']))
        axial = 2.5 + 8 * gap
        np.testing.assert_array_equal(result.valid, True)
        for actual, target in [(result.shift_factor[:, 0], factor), (result.reduced_dt[:, 0], duration),
                                  (result.reduced_time[:, 0], clock),
                                  (result.internal_strain[:, 0, 0, 0, 0], 0.625 - gap),
                                  (result.dissipation[:, 0], 2 * (previous**2 - gap**2)),
                                  (result.second_piola[:, 0, 0, 0], axial),
                                  (result.grid_force[:, 1, 0], -1.125 * axial)]:
            bound = 16 * np.finfo(np.float32).eps * (abs(target) + 1)
            ratio = abs(actual.astype(float) - target) / bound
            assert np.all(ratio <= 1)
            peak = max(peak, ratio.max())
        data.update(internal_strain=result.internal_strain, reduced_time=result.reduced_time)


def _scene(name, nenv):
    shape = (nenv, 4)
    index = np.arange(nenv)[:, None] + np.arange(4)[None, :]
    gradient = np.broadcast_to(np.eye(3), (*shape, 3, 3)).astype(np.float32)
    gradient[..., 0, 0] += (index % 9 - 3) / 16
    gradient[..., 1, 2] = (index % 5 - 2) / 16
    gradient[..., 2, 0] = (index % 7 - 3) / 32
    memory = np.full((*shape, 2, 3, 3), 0.03125, np.float32)
    memory[..., 0, 0, 0] = (index % 6 - 2) / 16
    memory[..., 1, 1, 1] = (index % 4 + 1) / 32
    nodes = ((index[..., None] + [0, 1, 2]) % 4).astype(np.int32)
    directions = np.broadcast_to([[-1, -1, 0.5], [1, 0, -0.5], [0, 1, 0]], (*shape, 3, 3)).astype(np.float32)
    data = dict(deformation_gradient=gradient, internal_strain=memory, reference_volume=(1 + index % 3) / 8,
                material=(index % 2).astype(np.int32), lame_lambda=[1.5, 2.25], shear_modulus=1.25,
                branch_modulus=[[2, 0.75], [1.5, 1]], relaxation_time=[[0.2, 1.4], [0.7, 2.5]],
                temperature=(index * 11 % 85 - 5).astype(np.float32), temperature_knots=[[10, 20, 50], [5, 25, 45]],
                shift_factors=[[4, 2, 0.5], [3, 0.75, 1.25]], dt=(0.13 + np.arange(nenv) % 5 / 16).astype(np.float32),
                node_index=nodes, weight_gradient=directions, particle_valid=np.ones(shape, bool),
                neighbor_valid=np.ones(nodes.shape, bool), nnode=4, reduced_time=(index % 7 / 8).astype(np.float32))
    if name == 'constant':
        data.update(temperature=22, dt=0.25, reduced_time=0.5)
    elif name == 'endpoints':
        data.update(temperature_knots=[10, 20, 50], temperature=np.array([-50, 10, 20, 50], np.float32))
    elif name == 'single':
        data.update(temperature_knots=[5], shift_factors=[1.5], branch_modulus=2, relaxation_time=0.4,
                    internal_strain=memory[:, :, :1])
    elif name == 'shared':
        nodes[:] = [1, 1, 2]
        nodes[:, 0, 2] = 1
    elif name == 'unsupported':
        data['neighbor_valid'][:, ::2] = False
        nodes[:, ::2] = -1
        directions[:, ::2] = np.nan
        directions[:, 1, 0] = 0
        nodes[:, 1, 0] = 999
    elif name == 'frozen':
        data.update(branch_modulus=[0, 1], relaxation_time=[np.nan, 1.5])
        memory[..., 0, :, :] = np.nan
    elif name == 'steps':
        data['dt'][:] = [0, 1e-7, 1e-3, 1, 200, -1, np.inf]
    elif name == 'bad_curve':
        data['temperature_knots'][1][1] = 5
        data['temperature'][0, 0] = np.nan
    elif name == 'bad_factor':
        data['shift_factors'][0][-1] = -1
        data['material'][0, 1] = 2
    elif name == 'bad_state':
        gradient[0, 0, 0, 0] = -1
        data['particle_valid'][1, 0] = False
        data['reduced_time'][2, 1] = np.nan
        memory[3, 2, 1, 0, 0] = np.inf
        data['reference_volume'][4, 3] = 0
    elif name == 'bad_branch':
        data['relaxation_time'][1][1] = 0
    return data


def _launch(program, state, backend, folder, monkeypatch):
    from neuron_sim.mpm.thermal.mpm_thermo_relaxation import kernel as device

    batches = []
    for index, args in enumerate(program.batches(state)):
        if backend == 'nki':
            outputs = program.simulate_batch(*args)
        else:
            from tests.support.compiled import compile_trn2

            path = folder / str(index)
            path.mkdir(parents=True)
            neff, outputs = compile_trn2(program.function, *args, artifacts_dir=str(path), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
        assert np.isin(outputs[-1], [0, 1]).all()
        batches.append(outputs)
    assert len(batches) == (state.nenv + 127) // 128
    fields = []
    for name, parts in zip(program.writes, zip(*batches, strict=True), strict=True):
        host = getattr(state, name)
        assert all(part.dtype == np.float32 and part.shape[:2] == (128, 1) for part in parts)
        packed = np.concatenate(parts).reshape(-1, *host.shape[1:])
        tail = packed[state.nenv:]
        np.testing.assert_array_equal(tail, np.broadcast_to(packed[0], tail.shape))
        fields.append(packed[:state.nenv].astype(host.dtype, copy=False))
    return device.ThermoRelaxation(*fields)


def _check(actual, target, state, frame):
    np.testing.assert_array_equal(actual.valid, target.valid, strict=True)
    env, particle = np.nonzero(target.valid)
    rows = state.material[env, particle]
    knots = state.temperature_knots[env, rows]
    temp = state.temperature[env, particle]
    endpoint = (temp <= knots[:, 0]) | (temp >= knots[:, -1]) | (temp[:, None] == knots).any(axis=1)
    fixed = (env[endpoint], particle[endpoint])
    np.testing.assert_array_equal(actual.shift_factor[fixed], target.shift_factor[fixed])
    frozen = np.ones(state.internal_strain.shape[:3], bool)
    frozen[env, particle] = (state.branch_modulus[env, rows] == 0) | (target.reduced_dt[env, particle, None] == 0)
    np.testing.assert_array_equal(actual.internal_strain[frozen].view(np.uint32),
                                  state.internal_strain[frozen].view(np.uint32))
    stopped = target.reduced_dt == 0
    np.testing.assert_array_equal(actual.reduced_time[stopped].view(np.uint32),
                                  state.reduced_time[stopped].view(np.uint32))
    np.testing.assert_array_equal(actual.dissipation[stopped], 0)
    for name in target._fields[:-1]:
        result, expected = getattr(actual, name), getattr(target, name)
        assert result.shape == expected.shape and result.dtype == expected.dtype == np.float32
        finite = np.isfinite(expected)
        np.testing.assert_array_equal(result[~finite], expected[~finite])
        assert np.isfinite(result[finite]).all()
        if name == 'grid_force':
            scale = np.zeros(expected.shape, np.float64)
            slots = np.nonzero(np.any(target.slot_force != 0, axis=-1))
            np.add.at(scale, (slots[0], state.node_index[slots]), np.abs(target.slot_force[slots]))
            np.testing.assert_array_equal(result[scale == 0], 0)
            scale = frame * (scale + 1)
        else:
            if name not in ('internal_strain', 'reduced_time'):
                np.testing.assert_array_equal(result[~target.valid], 0)
            scale = np.abs(expected.astype(np.float64)) + 1
        error = np.abs(result[finite].astype(np.float64) - expected[finite])
        ratio = error / (16 * np.finfo(np.float32).eps * scale[finite])
        assert ratio.max(initial=0) <= 1, name


@pytest.mark.simulator
@pytest.mark.parametrize('backend', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize(('name', 'nenv'), [
    ('constant', 1), ('changing', 7), ('reset', 7), ('endpoints', 7), ('single', 1), ('mixed', 129),
    ('shared', 7), ('shared', 129), ('unsupported', 7), ('frozen', 7), ('steps', 7), ('bad_curve', 7),
    ('bad_factor', 7), ('bad_state', 7), ('bad_branch', 7), ('switch', 7),
])
def test_relaxation(backend, name, nenv, tmp_path, monkeypatch):
    from neuron_sim.mpm.thermal.mpm_thermo_relaxation import kernel as device
    from neuron_sim.runtime.conv import CAPACITY

    inputs = _scene(name, nenv)
    model, state = device.prepare(**inputs)
    program = device.build(model)
    assert 0 < program.sbuf_peak <= CAPACITY
    frames = 3 if name in ('constant', 'changing', 'reset', 'switch') else 1
    incoming = {}
    for frame in range(1, frames + 1):
        if frame > 1:
            if name == 'changing':
                inputs['temperature'] += 17 if frame == 2 else -32
                inputs['dt'] *= 0.5
            elif name == 'switch':
                inputs['material'] = 1 - inputs['material']
                inputs['shift_factors'][1][1] = 0.5 * frame
                inputs['node_index'] = (inputs['node_index'] + 1) % model.nnode
            elif name == 'reset' and frame == 3:
                for field in ('internal_strain', 'reduced_time'):
                    inputs[field][:, ::2] = 0
                    incoming[field][:, ::2] = 0
            _, state = device.prepare(**(inputs | incoming))
        expected = reference.run(**inputs)
        actual = _launch(program, state, backend, tmp_path / str(frame), monkeypatch)
        _check(actual, expected, state, frame)
        incoming = dict(internal_strain=actual.internal_strain, reduced_time=actual.reduced_time)
        inputs.update(internal_strain=expected.internal_strain, reduced_time=expected.reduced_time)
