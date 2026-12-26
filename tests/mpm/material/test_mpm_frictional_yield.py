"""Analytic stress paths and independent invariant and force reconstruction.

The kernel cases run the same float32 stress paths on NKI and the compiled trn2 program.
"""

import math
from itertools import count
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.mpm.material.mpm_frictional_yield.reference import mpm_frictional_yield


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def inputs(dtype, count=1, particles=1):
    shape = (count, particles)
    nodes = np.broadcast_to([1, 0, 1, 2], (*shape, 4)).copy()
    gradients = [[1, 2, -1], [-2, 1, 1], [1, -1, 2], [0, -2, -2]]
    return dict(trial_stress=np.zeros((*shape, 3, 3), dtype), plastic_shear=np.full(shape, 0.25, dtype),
                volume=np.ones(shape, dtype), material=np.zeros(shape, int), shear_modulus=np.array([8, 16], dtype),
                friction=np.array([0.5, 1], dtype), material_valid=np.ones(2, bool), node_index=nodes,
                weight_gradient=np.broadcast_to(np.array(gradients, dtype), (*nodes.shape, 3)).copy(),
                particle_valid=np.ones(shape, bool), neighbor_valid=np.ones_like(nodes, bool), nnode=4)


def shear_trial(pressure, shear):
    return np.array([[-pressure, shear, 0], [shear, -pressure, 0], [0, 0, -pressure]])


@pytest.mark.parametrize('pressure', [0, 8, -2, 0.1])
def test_hydrostatic(dtype, pressure):
    data = inputs(dtype)
    data['trial_stress'][:] = -pressure * np.eye(3)
    with np.errstate(all='raise'):
        result = mpm_frictional_yield(**data)
    trace = np.trace(data['trial_stress'][0, 0].astype(float))
    assert_array_equal(result.trial_pressure, dtype(-trace / 3))
    assert_array_equal(result.trial_deviator, 0)
    assert_array_equal(result.trial_shear, 0)
    assert_array_equal(result.increment, 0)
    assert_array_equal(result.plastic_shear, data['plastic_shear'])
    assert_array_equal(result.stress, data['trial_stress'] if pressure > 0 else 0)
    assert_array_equal(result.slot_force, max(pressure, 0) * data['weight_gradient'])


@pytest.mark.parametrize('pressure,returned,increment', [(-1, 0, 0), (0, 0, 0.5), (2, -1, 0.375),
                                                         (8, -4, 0), (12, -4, 0)])
def test_reference_confinement(dtype, pressure, returned, increment):
    data = inputs(dtype)
    data['trial_stress'][:] = shear_trial(pressure, -4)
    result = mpm_frictional_yield(**data)
    assert_array_equal(result.trial_pressure, pressure)
    assert_array_equal(result.trial_shear, 4)
    assert_array_equal(result.trial_deviator[0, 0], shear_trial(0, -4))
    assert_array_equal(result.stress[0, 0], shear_trial(max(0, pressure), returned))
    assert_array_equal(result.increment, increment)
    assert_array_equal(result.plastic_shear, 0.25 + increment)
    assert_array_equal(result.valid, True)
    if pressure <= 0:
        assert_array_equal(result.grid_force, 0)


def test_reference_unload_reload(dtype):
    data = inputs(dtype)
    data['trial_stress'][:] = shear_trial(4, 0)
    for change, returned, increment, history in [(6, 2, 0.5, 0.75), (0, 2, 0, 0.75), (-1, 1, 0, 0.75),
                                                  (-6, -2, 0.375, 1.125), (2, 0, 0, 1.125)]:
        data['trial_stress'] += shear_trial(0, change)
        previous = data['plastic_shear'].copy()
        result = mpm_frictional_yield(**data)
        assert_array_equal(data['plastic_shear'], previous)
        assert_array_equal(result.increment, increment)
        assert_array_equal(result.plastic_shear, history)
        assert_array_equal(result.stress[0, 0], shear_trial(4, returned))
        data.update(trial_stress=result.stress, plastic_shear=result.plastic_shear)


def reference(data):
    trial = data['trial_stress'].astype(float)
    shape = trial.shape[:2]
    pressure, radius, increment = np.zeros((3, *shape))
    deviator, stress = np.zeros((2, *trial.shape))
    slots = np.zeros_like(data['weight_gradient'], dtype=float)
    phases = np.zeros((shape[0], data['nnode'], len(data['friction']), 3))
    magnitude = np.zeros_like(phases)
    for env, particle in np.ndindex(shape):
        key = env, particle
        phase = data['material'][key]
        tensor = trial[key]
        normal = tensor.diagonal()
        pressure[key] = -sum(normal) / 3
        deviator[key] = tensor + pressure[key] * np.eye(3)
        pairs = [(0, 1), (1, 2), (2, 0)]
        radius[key] = math.sqrt(sum((normal[row] - normal[col])**2 / 6 + tensor[row, col]**2
                                    for row, col in pairs))
        if pressure[key] < 0:
            continue
        limit = pressure[key] * float(data['friction'][phase])
        stress[key] = tensor
        if radius[key] > limit:
            stress[key] = deviator[key] * (limit / radius[key]) - pressure[key] * np.eye(3)
            removed = tensor - stress[key]
            lost_shear = math.sqrt(sum(value**2 for value in removed.flat) / 2)
            increment[key] = lost_shear / float(data['shear_modulus'][phase])
        for slot, node in enumerate(data['node_index'][key]):
            gradient = data['weight_gradient'][key][slot]
            for row in range(3):
                force = -float(data['volume'][key]) * sum(stress[key][row, col] * float(gradient[col])
                                                          for col in range(3))
                slots[key][slot, row] = force
                phases[env, node, phase, row] += force
                magnitude[env, node, phase, row] += abs(force)
    return (pressure, deviator, radius, increment, data['plastic_shear'] + increment, stress, slots,
            phases, phases.sum(axis=2)), magnitude


@pytest.mark.parametrize('count', [1, 7, 129])
def test_reference_shared_nodes(dtype, count):
    data = inputs(dtype, count, 5)
    data['material'][:] = [0, 1, 0, 1, 0]
    mixed = [[-2, 4, 0], [4, -8, 0], [0, 0, -5]]
    data['trial_stress'][:] = [mixed, mixed, shear_trial(4, 1), shear_trial(2, 6), shear_trial(-1, 3)]
    data['volume'][:, 0] = (np.arange(count) + 1) / 8
    data['node_index'][:, 1] = [2, 1, 1, 0]
    expected, _ = reference(data)
    result = mpm_frictional_yield(**data)
    for actual, target in zip(result[:-1], expected, strict=True):
        assert actual.dtype == dtype
        assert_array_equal(actual, target)
    assert_array_equal(result.valid, data['particle_valid'], strict=True)
    assert_array_equal(result.material_force.sum(axis=1), 0)


def test_float32_mixed():
    data = inputs(np.float32, 129, 5)
    rng = np.random.default_rng(35)
    sample = rng.uniform(-0.8, 0.8, data['trial_stress'].shape)
    data['trial_stress'][:] = sample + sample.swapaxes(-1, -2) - np.eye(3) * np.arange(5)[:, None, None]
    data['material'][:] = rng.integers(2, size=(129, 5))
    data['friction'][:] = [0.37, 0.82]
    data['shear_modulus'][:] = [4.7, 7.3]
    data['volume'][:] = rng.uniform(0.1, 1, (129, 5))
    data['weight_gradient'][:] = rng.uniform(-1, 1, data['weight_gradient'].shape)
    expected, magnitude = reference(data)
    result = mpm_frictional_yield(**data)
    assert_array_equal(result.valid, data['particle_valid'], strict=True)
    ratios = []
    for actual, target in zip(result[:-1], expected, strict=True):
        assert actual.dtype == np.float32
        scale = abs(target)
        if actual is result.material_force:
            scale = magnitude
        elif actual is result.grid_force:
            scale = magnitude.sum(axis=2)
        bound = 16 * np.finfo(np.float32).eps * (scale + 1)
        ratios.append(float(np.max(abs(actual - target) / bound)))
        assert ratios[-1] <= 1


def test_particle_and_material_masks(dtype):
    data = inputs(dtype, particles=10)
    data['trial_stress'][:] = shear_trial(4, 6)
    data['material'][:] = [0, 1, -1, 2, 0, 0, 0, 0, 0, 0]
    data['material_valid'][1] = False
    data['particle_valid'][0, 4] = False
    data['trial_stress'][0, 5] = np.nan
    data['volume'][0, 6:8] = [0, np.inf]
    data['plastic_shear'][0, 8:] = [-1, np.nan]
    data['weight_gradient'][:, 1:] = np.nan
    data['node_index'][:, 1:] = -1
    with np.errstate(all='raise'):
        result = mpm_frictional_yield(**data)
    assert_array_equal(result.valid, np.arange(10)[None] == 0, strict=True)
    for field in result[:4] + (result.stress, result.slot_force):
        assert_array_equal(field[:, 1:], 0)
    assert_array_equal(result.plastic_shear[:, 1:], data['plastic_shear'][:, 1:])
    assert_array_equal(result.plastic_shear[:, 0], 0.75)
    assert_array_equal(result.material_force[:, :, 1], 0)
    assert_array_equal(result.grid_force[0, 0], [-10, 8, 4])


@pytest.mark.parametrize('field,bad', [('friction', -1), ('friction', np.nan), ('shear_modulus', 0),
                                       ('shear_modulus', np.inf)])
def test_invalid_table(dtype, field, bad):
    data = inputs(dtype, particles=2)
    data[field][0] = bad
    data['material'][0, 1] = 1
    data['trial_stress'][:] = shear_trial(2, 6)
    result = mpm_frictional_yield(**data)
    assert_array_equal(result.valid, [[False, True]])
    assert_array_equal(result.plastic_shear, [[0.25, 0.5]])
    assert_array_equal(result.material_force[:, :, 0], 0)
    assert_array_equal(result.stress[0, 1], shear_trial(2, 2))


def test_no_support(dtype):
    data = inputs(dtype)
    data['friction'][0] = 0
    data['trial_stress'][:] = shear_trial(2, 6)
    data['neighbor_valid'][..., :2] = False
    data['weight_gradient'][..., :2, :] = np.nan
    data['weight_gradient'][..., 2:, :] = 0
    data['node_index'][:] = -1
    result = mpm_frictional_yield(**data)
    assert_array_equal(result.stress[0, 0], shear_trial(2, 0))
    assert_array_equal(result.plastic_shear, 1)
    assert_array_equal(result.slot_force, 0)
    assert_array_equal(result.grid_force, 0)


@pytest.mark.parametrize('node', [-1, 4])
def test_bad_node(dtype, node):
    data = inputs(dtype)
    data['trial_stress'][:] = shear_trial(2, 6)
    data['node_index'][0, 0, 2] = node
    with pytest.raises(IndexError, match='node'):
        mpm_frictional_yield(**data)


BOUND = 16 * np.finfo(np.float32).eps


def particles(nenv):
    shape = (nenv, 5)
    index = np.arange(nenv)[:, None]
    trial = np.zeros((*shape, 3, 3), np.float32)
    pressure = [2, 12, 4, 6, 8] + index % 3
    trial[..., range(3), range(3)] = -pressure[..., None]
    trial[..., 0, 1] = trial[..., 1, 0] = [4, -4, 6, 2, -9]
    nodes = (np.array([[0, 1], [1, 1], [0, 1], [1, 0], [0, 0]]) + index[..., None]) % 3
    gradient = np.broadcast_to(np.array([[1, -2, 1], [-.5, 1, 2]], np.float32), (*shape, 2, 3)).copy()
    return dict(trial_stress=trial, plastic_shear=np.full(shape, .25, np.float32) + index.astype(np.float32) / 16,
                volume=np.broadcast_to(np.array([1, .5, .25, 2, 1], np.float32), shape).copy(),
                material=(np.array([0, 0, 1, 1, 0]) + index) % 2, shear_modulus=np.array([8, 16], np.float32),
                friction=np.array([.5, .75], np.float32), material_valid=np.ones(2, bool), node_index=nodes,
                weight_gradient=gradient, particle_valid=np.ones(shape, bool),
                neighbor_valid=np.ones(nodes.shape, bool), nnode=3)


def compare(actual, expected, data):
    reference = expected._asdict()
    reference['flowing'] = expected.increment > 0
    terms = np.zeros_like(expected.material_force, dtype=np.float64)
    env, particle, slot = np.nonzero(expected.valid[..., None] & data['neighbor_valid']
                                     & (data['weight_gradient'] != 0).any(axis=-1))
    node = data['node_index'][env, particle, slot]
    material = data['material'][env, particle]
    np.add.at(terms, (env, node, material), np.abs(expected.slot_force[env, particle, slot]))
    sums = {'material_force': terms, 'grid_force': np.abs(expected.material_force.astype(float)).sum(axis=2)}
    ratios = {}
    for name, target in reference.items():
        value = actual[name]
        if target.dtype == bool:
            assert value.dtype == np.int32
            np.testing.assert_array_equal(value, target)
            continue
        assert value.dtype == target.dtype == np.float32
        assert np.isfinite(value).all()
        error = np.abs(value.astype(float) - target)
        ratio = error / (BOUND * (sums.get(name, np.abs(target.astype(float))) + 1))
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        ratios[name] = (float(ratio.max()), float(error.max()), int(worst[0]))
        assert ratio.max() <= 1, (name, worst, value[worst], target[worst], ratios[name])
    resting = ~reference['flowing']
    np.testing.assert_array_equal(actual['plastic_shear'][resting], data['plastic_shear'][resting])
    np.testing.assert_array_equal(actual['increment'][resting], 0)
    np.testing.assert_array_equal(actual['stress'][resting], expected.stress[resting])
    np.testing.assert_array_equal(actual['slot_force'][~data['neighbor_valid']], 0)


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, tmp_path, monkeypatch):
    from neuron_sim.mpm.material.mpm_frictional_yield.kernel import BINDING, build

    kernel = build(nparticle=5, nmaterial=2, nnode=3, nslot=2)
    launches = count()
    assert kernel.sbuf_peak <= 212984
    if request.param == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        from tests.support.compiled import compile_trn2

    def check(data):
        nenv = len(data['volume'])
        inputs = SimpleNamespace(nenv=nenv, **data)
        for name in ('shear_modulus', 'friction', 'material_valid'):
            setattr(inputs, name, np.broadcast_to(data[name], (nenv, len(data[name]))))
        batches = []
        for args in kernel.batches(inputs):
            if request.param == 'nki':
                outputs = kernel.simulate_batch(*args)
            else:
                folder = tmp_path / str(next(launches))
                folder.mkdir()
                neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
            batches.append(dict(zip(BINDING.writes, outputs, strict=True)))
        assert len(batches) == (nenv + 127) // 128
        reference = mpm_frictional_yield(**data)
        actual = {}
        for name in BINDING.writes:
            shape = reference.valid.shape if name == 'flowing' else getattr(reference, name).shape
            physical = np.concatenate([batch[name] for batch in batches]).reshape(-1, *shape[1:])
            assert len(physical) == 128 * len(batches)
            actual[name] = physical[:nenv]
        compare(actual, reference, data)
        return SimpleNamespace(**actual)

    return check


@pytest.mark.simulator
def test_kernel_confinement(run):
    data = particles(1)
    result = run(data)
    np.testing.assert_array_equal(result.flowing[0], [1, 0, 1, 0, 1])
    np.testing.assert_array_equal(result.stress[0, :2, 0, 1], [1, -4])
    np.testing.assert_array_equal(result.increment[0, :2], [.375, 0])


@pytest.mark.simulator
def test_kernel_unload_reload(run):
    data = particles(1)
    for change, returned, history in [(0, 1, .625), (-.5, .5, .625), (-5, -1, 1.0625)]:
        trial = data['trial_stress']
        trial[:, 0, 0, 1] += change
        trial[:, 0, 1, 0] += change
        result = run(data)
        assert abs(result.stress[0, 0, 1, 0] - returned) <= BOUND * (abs(returned) + 1)
        assert abs(result.plastic_shear[0, 0] - history) <= BOUND * (history + 1)
        data.update(trial_stress=result.stress, plastic_shear=result.plastic_shear)


@pytest.mark.simulator
def test_tension_and_hydrostatic(run):
    data = particles(7)
    data['trial_stress'][:, :2] *= -1
    data['trial_stress'][:, 2:] = -3.5 * np.eye(3)
    result = run(data)
    np.testing.assert_array_equal(result.stress[:, :2], 0)
    np.testing.assert_array_equal(result.trial_shear[:, 2:], 0)
    np.testing.assert_array_equal(result.plastic_shear, data['plastic_shear'])


@pytest.mark.simulator
def test_cone_boundary_and_zero_pressure(run):
    data = particles(1)
    data['trial_stress'][0, 0, range(3), range(3)] = -8
    data['trial_stress'][0, 1, range(3), range(3)] = 0
    data['trial_stress'][0, 2] = 0
    result = run(data)
    np.testing.assert_array_equal(result.flowing[0, :3], [0, 1, 0])
    np.testing.assert_array_equal(result.stress[0, 1:3], 0)
    assert result.increment[0, 1] == .5


@pytest.mark.simulator
def test_kernel_shared_nodes(run):
    data = particles(129)
    data['trial_stress'][..., 2, 2] -= 1.25
    data['trial_stress'][..., 0, 2] = data['trial_stress'][..., 2, 0] = .75
    data['trial_stress'][..., 1, 2] = data['trial_stress'][..., 2, 1] = -1.5
    data['neighbor_valid'][::3, 1, 1] = False
    data['weight_gradient'][-1] *= 3
    result = run(data)
    assert np.all(np.any(result.material_force[0, 0] != 0, axis=1))
    assert not np.array_equal(result.grid_force[0], result.grid_force[128])


@pytest.mark.simulator
def test_material_rebinding(run):
    data = particles(7)
    before = run(data)
    data['shear_modulus'][:] = [13, 7]
    data['friction'][:] = [1.25, .125]
    after = run(data)
    assert np.any(before.flowing != after.flowing)
    assert np.any(before.plastic_shear != after.plastic_shear)


@pytest.mark.simulator
def test_invalid_and_missing_support(run):
    data = particles(7)
    data['particle_valid'][0, 1] = False
    data['material'][1, :2] = [-1, 2]
    data['material_valid'][1] = False
    data['volume'][2, 0] = 0
    data['trial_stress'][4, 0, 0, 0] = np.nan
    data['neighbor_valid'][-1] = False
    data['node_index'][-1] = -1
    data['weight_gradient'][0, 0] = 0
    data['node_index'][0, 0] = 99
    result = run(data)
    assert result.flowing[-1, 0]
    np.testing.assert_array_equal(result.grid_force[-1], 0)
