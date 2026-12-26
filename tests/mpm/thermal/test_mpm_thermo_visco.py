"""Dense right solves, independent branch energy differences and nodal sums.

Compare independent device and float32 trajectories, including rejected resets.
"""

import inspect
import math
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.mpm.thermal.mpm_thermo_visco import static as schema
from neuron_sim.mpm.thermal.mpm_thermo_visco.reference import ThermoVisco, run
from neuron_sim.mpm.thermal.mpm_thermo_visco.static import BINDING
from neuron_sim.mpm.thermal.mpm_thermo_visco import reference


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def scene(dtype, environments=1, particles=1):
    shape = (environments, particles)

    def field(value):
        return np.broadcast_to(np.asarray(value, dtype), (*shape, *np.shape(value))).copy()

    return dict(deformation_gradient=field(np.eye(3)), internal_strain=field(np.zeros((2, 3, 3))),
                reference_volume=field(0.5), material=np.zeros(shape, np.int32),
                lame_lambda=np.array([0.5, 0.25], dtype), shear_modulus=np.array([0.25, 0.5], dtype),
                branch_modulus=np.array([[0.5, 0.25], [0.125, 0.375]], dtype),
                relaxation_time=np.array([[1, 0.5], [0.75, 2]], dtype) / dtype(math.log(2)),
                temperature=field(24), temperature_knots=np.array([[16, 24], [18, 26]], dtype),
                shift_factors=np.array([[3, 1], [2, 0.5]], dtype), dt=np.ones(environments, dtype),
                node_index=np.broadcast_to([2, 0, 2, 1], (*shape, 4)).copy(), nnode=4,
                weight_gradient=field([[1, 0, 0], [0, 1, 0], [0, 0, -1], [-1, -1, 1]]),
                particle_valid=np.ones(shape, bool), neighbor_valid=np.ones((*shape, 4), bool),
                reference_temperature=field(20), expansion_coefficient=field([0.25, 0, 0]),
                reference_axes=field(np.eye(3)), reduced_time=field(0.25))


def test_ports():
    assert BINDING is schema.BINDING and schema.STAGES == ()
    assert BINDING.segment == 'mpm_thermo_visco'
    assert tuple(inspect.signature(run).parameters) == (*BINDING.reads, 'nnode')
    assert ThermoVisco._fields == BINDING.writes


def reference_reference(data, history, clock):
    shape = clock.shape
    expected = {name: np.zeros((*shape, 3, 3)) for name in
                ('thermal_gradient', 'elastic_gradient', 'strain', 'second_piola', 'kirchhoff')}
    for name in ('shift_factor', 'reduced_dt', 'reduced_time', 'dissipation'):
        expected[name] = np.zeros(shape)
    expected['internal_strain'] = np.zeros(history.shape)
    expected['slot_force'] = np.zeros(data['weight_gradient'].shape)
    expected['grid_force'] = np.zeros((shape[0], data['nnode'], 3))
    magnitude = np.zeros_like(expected['grid_force'])
    for index in np.ndindex(shape):
        env, particle = index
        group = data['material'][index]
        temperature = float(data['temperature'][index])
        delta = temperature - float(data['reference_temperature'][index])
        axes = data['reference_axes'][index].astype(float)
        stretches = 1 + delta * data['expansion_coefficient'][index].astype(float)
        thermal = axes.T @ np.diag(stretches) @ axes
        mechanical = np.linalg.solve(thermal.T, data['deformation_gradient'][index].T).T
        strain = (mechanical.T @ mechanical - np.eye(3)) / 2
        factor = np.interp(temperature, data['temperature_knots'][group], data['shift_factors'][group])
        duration = float(data['dt'][env]) / factor
        expected['thermal_gradient'][index] = thermal
        expected['elastic_gradient'][index] = mechanical
        expected['strain'][index] = strain
        expected['shift_factor'][index] = factor
        expected['reduced_dt'][index] = duration
        expected['reduced_time'][index] = clock[index] + duration
        stress = float(data['lame_lambda'][group]) * strain.trace() * np.eye(3)
        stress += 2 * float(data['shear_modulus'][group]) * strain
        volume = float(data['reference_volume'][index])
        for branch, modulus in enumerate(data['branch_modulus'][group].astype(float)):
            before = strain - history[env, particle, branch]
            after = before * math.exp(-duration / float(data['relaxation_time'][group, branch]))
            expected['internal_strain'][env, particle, branch] = strain - after
            expected['dissipation'][index] += volume * modulus * (np.vdot(before, before) - np.vdot(after, after))
            stress += 2 * modulus * after
        expected['second_piola'][index] = stress
        spatial = mechanical @ stress @ mechanical.T
        expected['kirchhoff'][index] = spatial
        for slot, node in enumerate(data['node_index'][index]):
            if data['neighbor_valid'][env, particle, slot]:
                force = -volume * spatial.dot(data['weight_gradient'][env, particle, slot])
                expected['slot_force'][env, particle, slot] = force
                expected['grid_force'][env, node] += force
                magnitude[env, node] += abs(force)
    return expected, magnitude


@pytest.mark.parametrize('environments', [1, 7, 129])
@pytest.mark.parametrize('expand', [False, True])
def test_rotated_cycle(dtype, environments, expand):
    data = scene(dtype, environments, 3)
    data['material'][:, 1] = 1
    data['reference_axes'][:, 1] = [[0.6, 0.8, 0], [-0.8, 0.6, 0], [0, 0, 1]]
    data['reference_axes'][:, 2] = np.array([[1, 2, 2], [2, 1, -2], [-2, 2, -1]]) / 3
    data['expansion_coefficient'][:] = [1/64, -1/128, 1/256] if expand else 0
    data['reference_temperature'][:] = [20, 21, 19]
    data['reference_volume'][:] = [0.25, 0.375, 0.125]
    data['neighbor_valid'][::2, 1, 2] = False
    data['node_index'][::2, 1, 2] = -1
    data['deformation_gradient'][:, 1, 0, 1] = 0.1875
    data['deformation_gradient'][:, 2, 2, 0] = np.linspace(-0.125, 0.125, environments)
    data['internal_strain'][..., 0, 1, 1] = 0.0625
    data['dt'][:] = np.linspace(0.1, 0.7, environments)
    history = data['internal_strain'].astype(float)
    clock = data['reduced_time'].astype(float)
    peak = 0
    for temperature in (14, 20, 28, 22, 14):
        data['temperature'][:] = temperature + np.array([0, 0.5, -0.25])
        expected, magnitude = reference_reference(data, history, clock)
        previous = data['internal_strain'].copy()
        result = run(**data)
        np.testing.assert_array_equal(data['internal_strain'], previous, strict=True)
        np.testing.assert_array_equal(result.valid, True)
        np.testing.assert_array_equal(result.invalid_frame | result.nonpositive_stretch, False)
        np.testing.assert_array_equal(result.grid_force[:, 3], 0)
        np.testing.assert_array_equal(result.slot_force[~data['neighbor_valid']], 0)
        assert (result.dissipation >= 0).all()
        for name, target in expected.items():
            actual = getattr(result, name)
            assert actual.dtype == dtype and actual.shape == target.shape
            scale = magnitude if name == 'grid_force' else abs(target)
            ratio = abs(actual.astype(float) - target) / (16 * np.finfo(dtype).eps * (1 + scale))
            assert ratio.max() <= 1, (temperature, name, ratio.max())
            peak = max(peak, ratio.max())
        history, clock = expected['internal_strain'], expected['reduced_time']
        data.update(internal_strain=result.internal_strain, reduced_time=result.reduced_time)


@pytest.mark.parametrize('axis', [0, 1, 2])
def test_free_expansion(dtype, axis):
    data = scene(dtype)
    data['reference_axes'][:] = np.roll(np.eye(3), axis, axis=1)
    data['deformation_gradient'][0, 0, axis, axis] = 2
    result = run(**data)
    np.testing.assert_array_equal(result.thermal_gradient, data['deformation_gradient'], strict=True)
    np.testing.assert_array_equal(result.elastic_gradient[0, 0], np.eye(3))
    np.testing.assert_array_equal(result.reduced_time, 1.25)
    for value in (result.strain, result.internal_strain, result.dissipation, result.second_piola,
                  result.kirchhoff, result.slot_force, result.grid_force):
        np.testing.assert_array_equal(value, 0)


def test_oblique_free(dtype):
    data = scene(dtype)
    data['reference_axes'][:] = [[0.6, 0, 0.8], [0, 1, 0], [-0.8, 0, 0.6]]
    direction = data['reference_axes'][0, 0, 0]
    data['deformation_gradient'][0, 0] += np.outer(direction, direction)
    result = run(**data)
    np.testing.assert_array_equal(result.valid, True)
    np.testing.assert_array_equal(result.elastic_gradient[0, 0], np.eye(3))
    np.testing.assert_array_equal(result.internal_strain, 0)
    np.testing.assert_array_equal(result.grid_force, 0)


def test_history_cannot_broadcast(dtype):
    data = scene(dtype, 7)
    data['internal_strain'] = data['internal_strain'][:1]
    with pytest.raises(ValueError, match='history'):
        run(**data, reset=True)


def test_constrained(dtype):
    data = scene(dtype)
    result = run(**data)
    strain = -3/8
    axial = strain * (1 + 0.5 + 0.125)
    np.testing.assert_array_equal(result.strain[0, 0], np.diag([strain, 0, 0]))
    np.testing.assert_array_equal(result.internal_strain[0, 0, :, 0, 0], [strain/2, 3*strain/4])
    np.testing.assert_array_equal(result.second_piola[0, 0], np.diag([axial, strain/2, strain/2]))
    np.testing.assert_array_equal(result.dissipation, 0.5 * strain**2 * (0.5 * 0.75 + 0.25 * 15/16))
    np.testing.assert_array_equal(result.grid_force[0, 2], [-axial/8, 0, strain/4])
    np.testing.assert_array_equal(result.grid_force.sum(axis=1), 0)


def test_free_with_memory_and_reset(dtype):
    data = scene(dtype, 2, 2)
    data['deformation_gradient'][..., 0, 0] = 2
    data['internal_strain'][..., 0, 0, 0] = 0.25
    data['material'][1, 1] = 1
    data['internal_strain'][1, 1] = np.nan
    result = run(**data, reset=[[False, False], [False, True]])
    np.testing.assert_array_equal(result.valid, True)
    np.testing.assert_array_equal(result.strain, 0)
    np.testing.assert_array_equal(result.second_piola[..., 0, 0], [[-0.125, -0.125], [-0.125, 0]])
    np.testing.assert_array_equal(result.internal_strain[1, 1], 0)
    np.testing.assert_array_equal(result.dissipation[1, 1], 0)
    np.testing.assert_array_equal(result.dissipation[0], 3/256)
    np.testing.assert_array_equal(result.reduced_time[0], 1.25)
    assert result.reduced_time[1, 1] == dtype(1) / dtype(0.875)


def test_reset_before_relaxation(dtype):
    data = scene(dtype, 3, 2)
    data['internal_strain'].fill(0.5)
    data['dt'][2] = 0
    result = run(**data, reset=[True, False, False])
    np.testing.assert_array_equal(result.reduced_time[:, 0], [1, 1.25, 0.25])
    np.testing.assert_array_equal(result.internal_strain[:, 1, 0, 0, 0], [-3/16, 1/16, 0.5])
    np.testing.assert_array_equal(result.internal_strain[2], 0.5)
    np.testing.assert_array_equal(result.dissipation[2], 0)
    np.testing.assert_array_equal(result.second_piola[2, :, 0, 0], -3/8 - 1.5 * 7/8)


def test_reject_without_commit(dtype):
    data = scene(dtype, 1, 8)
    data['internal_strain'].fill(0.25)
    data['reference_axes'][0, 0, 0] = np.nan
    data['reference_axes'][0, 1, 0] = [1, 1, 0]
    data['temperature'][0, 2] = 12
    data['deformation_gradient'][0, 3, 0, 0] = -1
    data['particle_valid'][0, 4] = False
    data['reference_axes'][0, 4] = 0
    data['material'][0, 5:7] = [-1, 1]
    data['shift_factors'][1, 0] = 0
    data['node_index'][0, :7] = -1
    with np.errstate(all='raise'):
        result = run(**data, reset=True)
    np.testing.assert_array_equal(result.valid, [[False] * 7 + [True]])
    np.testing.assert_array_equal(result.invalid_frame, [[True, True] + [False] * 6])
    np.testing.assert_array_equal(result.nonpositive_stretch, [[False, False, True] + [False] * 5])
    np.testing.assert_array_equal(result.internal_strain[~result.valid], 0.25)
    np.testing.assert_array_equal(result.reduced_time[~result.valid], 0.25)
    for value in (result.thermal_gradient, result.elastic_gradient, result.shift_factor, result.reduced_dt,
                  result.strain, result.second_piola, result.kirchhoff, result.dissipation, result.slot_force):
        np.testing.assert_array_equal(value[~result.valid], 0)


def test_empty_support_frozen_branch(dtype):
    data = scene(dtype)
    data['branch_modulus'][0, 1] = 0
    data['relaxation_time'][0, 1] = np.nan
    data['internal_strain'][0, 0, 1] = 0.25
    data['node_index'].fill(-1)
    data['neighbor_valid'][..., :3] = False
    data['weight_gradient'][..., 3, :] = 0
    result = run(**data)
    np.testing.assert_array_equal(result.internal_strain[0, 0, :, 0, 0], [-3/16, 0.25])
    np.testing.assert_array_equal(result.second_piola[..., 0, 0], -9/16)
    np.testing.assert_array_equal(result.grid_force, 0)
    data['neighbor_valid'][..., 0] = True
    with pytest.raises(IndexError):
        run(**data)


def _scene(case, nenv):
    shape = (nenv, 4)
    index = np.arange(nenv)[:, None] * 5 + np.arange(4)

    def field(value):
        return np.broadcast_to(value, (*shape, *np.shape(value))).astype(np.float32)

    gradient = field(np.eye(3))
    axes = field([[.8, .6, 0], [-.6, .8, 0], [0, 0, 1]])
    memory = field(np.full((2, 3, 3), .03125))
    memory[..., 0, 0, 0] = (index % 7 - 3) / 32
    memory[..., 1, 2, 2] = (index % 5 + 1) / 32
    data = dict(deformation_gradient=gradient, internal_strain=memory, material=(index % 2).astype(np.int32),
                reference_volume=field(.375), lame_lambda=[.5, .75], shear_modulus=[.375, .5],
                branch_modulus=[[.5, .25], [.125, .375]], relaxation_time=[[.75, .25], [.375, 2]],
                temperature=(14 + index % 23).astype(np.float32), temperature_knots=[[16, 22, 30], [18, 24, 32]],
                shift_factors=[[2, 1, .5], [3, 1.5, .75]], dt=np.full(nenv, .25, np.float32),
                node_index=((index[..., None] + [0, 1, 0]) % 3).astype(np.int32), nnode=4,
                weight_gradient=field([[1, 0, -.5], [0, 1, .25], [-.75, -.25, .5]]),
                particle_valid=np.ones(shape, bool), neighbor_valid=np.ones((*shape, 3), bool),
                reference_temperature=20, expansion_coefficient=field([1 / 128, -1 / 256, 1 / 512]),
                reference_axes=axes, reduced_time=field(.625), reset=False)
    if case in ('free', 'memory'):
        data.update(reference_axes=np.eye(3), temperature=28, expansion_coefficient=[.03125, .015625, -.015625])
        gradient[:] = np.diag([1.25, 1.125, .875])
        if case == 'free':
            memory.fill(0)
    elif case == 'constrained':
        memory.fill(0)
        data.update(temperature=30)
    else:
        gradient[..., 0, 1] = (index % 11 - 5) / 32
        gradient[..., 2, 0] = .125
        gradient[..., 2, 2] += (index % 9 - 4) / 64
    if case == 'rejected':
        data['reset'] = True
        axes[:, 0, 0, 0] = 2
        data['temperature'][:, 1] = 28
        data['expansion_coefficient'][:, 1, 0] = -.25
        gradient[:, 2, 2, 2] = -1
        data['particle_valid'][::2, 3] = False
    elif case == 'rollback':
        data['reset'] = index % 3 != 0
        data['relaxation_time'][1][0] = 0
        data['reference_volume'][:, 0] = np.nan
        memory[:, 2] = np.nan
        data['reduced_time'][:, 2] = np.nan
    elif case == 'frozen':
        data['branch_modulus'][0][1] = 0
        data['dt'][::2] = 0
        data['reset'] = np.arange(nenv) % 3 == 0
    elif case == 'shared':
        data['node_index'][:] = 1
        data['neighbor_valid'][:, 0, 1] = False
        data['weight_gradient'][:, 3, 2] = 0
        data['node_index'][:, 3, 2] = -1
        data['weight_gradient'][:, 0, 1] = np.nan
    return data


def _launch(program, state, backend, folder, monkeypatch):
    from neuron_sim.mpm.thermal.mpm_thermo_visco import kernel as device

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
        for mask in outputs[-3:]:
            assert np.isin(mask, [0, 1]).all()
        batches.append(outputs)
    assert len(batches) == (state.nenv + 127) // 128
    fields = []
    for name, parts in zip(BINDING.writes, zip(*batches, strict=True), strict=True):
        host = getattr(state, name)
        dtype = np.int32 if host.dtype == bool else np.float32
        assert all(part.dtype == dtype and part.shape[:2] == (128, 1) for part in parts)
        packed = np.concatenate(parts).reshape(-1, *host.shape[1:])
        tail = packed[state.nenv:]
        np.testing.assert_array_equal(tail, np.broadcast_to(packed[0], tail.shape))
        fields.append(packed[:state.nenv].astype(host.dtype, copy=False))
    return device.ThermoVisco(*fields)


def _check(actual, expected, state, frame):
    for name in BINDING.writes[-3:]:
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name), strict=True)
    env, particle = np.nonzero(expected.valid)
    rows = state.material[env, particle]
    knots = state.temperature_knots[env, rows]
    temp = state.temperature[env, particle]
    fixed = (temp <= knots[:, 0]) | (temp >= knots[:, -1]) | (temp[:, None] == knots).any(axis=1)
    endpoint = (env[fixed], particle[fixed])
    np.testing.assert_array_equal(actual.shift_factor[endpoint], expected.shift_factor[endpoint])
    frozen = np.ones(state.internal_strain.shape[:3], bool)
    frozen[env, particle] = (state.branch_modulus[env, rows] == 0) | (expected.reduced_dt[env, particle, None] == 0)
    stopped = expected.reduced_dt == 0
    for name, mask in [('internal_strain', frozen), ('reduced_time', stopped)]:
        prior = getattr(state, name).copy()
        prior[state.reset & expected.valid] = 0
        np.testing.assert_array_equal(getattr(actual, name)[mask].view(np.uint32), prior[mask].view(np.uint32))
    np.testing.assert_array_equal(actual.dissipation[stopped], 0)
    for name in BINDING.writes[:-3]:
        result, target = getattr(actual, name), getattr(expected, name)
        assert result.shape == target.shape and result.dtype == target.dtype == np.float32
        finite = np.isfinite(target)
        np.testing.assert_array_equal(result[~finite], target[~finite])
        assert np.isfinite(result[finite]).all()
        if name == 'grid_force':
            terms = np.zeros(target.shape, np.float64)
            slots = np.nonzero(np.any(expected.slot_force != 0, axis=-1))
            np.add.at(terms, (slots[0], state.node_index[slots]), np.abs(expected.slot_force[slots]))
            np.testing.assert_array_equal(result[terms == 0], 0)
            scale = frame * (terms + 1)
        else:
            if name not in ('internal_strain', 'reduced_time'):
                np.testing.assert_array_equal(result[~expected.valid], 0)
            scale = np.abs(target.astype(np.float64)) + 1
        error = np.abs(result[finite].astype(np.float64) - target[finite])
        ratio = error / (16 * np.finfo(np.float32).eps * scale[finite])
        assert ratio.max(initial=0) <= 1, name


@pytest.mark.simulator
@pytest.mark.parametrize('backend', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize(('case', 'nenv'), [
    ('free', 1), ('memory', 7), ('constrained', 7), ('rotated', 129), ('shared', 7),
    ('frozen', 7), ('rejected', 7), ('rollback', 7), ('cycle', 7), ('switch', 7),
])
def test_thermo_visco(case, nenv, backend, tmp_path, monkeypatch):
    from neuron_sim.mpm.thermal.mpm_thermo_visco import kernel as device
    from neuron_sim.runtime.conv import CAPACITY

    inputs = _scene(case, nenv)
    model, state = device.prepare(**inputs)
    program = device.build(model)
    assert device.BINDING is BINDING and program.writes == BINDING.writes and program.reads == BINDING.reads
    assert 0 < program.sbuf_peak <= CAPACITY
    frames = {'cycle': 3, 'switch': 2}.get(case, 1)
    incoming = {}
    for frame in range(1, frames + 1):
        if frame > 1:
            inputs['temperature'] += 9 if frame == 2 else -15
            if case == 'switch':
                inputs['material'] = 1 - inputs['material']
                inputs['reset'] = inputs['material'] == 0
                inputs['reference_axes'] = np.eye(3)
                inputs['shift_factors'][1][1] = 1.25
            _, state = device.prepare(**(inputs | incoming))
        expected = reference.run(**inputs)
        actual = _launch(program, state, backend, tmp_path / str(frame), monkeypatch)
        _check(actual, expected, state, frame)
        if case == 'free':
            for value in (actual.strain, actual.kirchhoff, actual.grid_force, actual.dissipation):
                np.testing.assert_array_equal(value, 0)
        incoming = dict(internal_strain=actual.internal_strain, reduced_time=actual.reduced_time)
        inputs.update(internal_strain=expected.internal_strain, reduced_time=expected.reduced_time)
