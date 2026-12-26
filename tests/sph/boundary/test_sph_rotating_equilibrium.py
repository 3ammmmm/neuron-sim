"""Analytic equilibria, directed Poly6 sums and independent frame transport.

Compare every physical batch to the independent float32 reference step.
"""

import inspect
import math
from pathlib import Path

import mujoco
import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.sph.boundary.sph_rotating_equilibrium.static import BINDING, STAGES
from neuron_sim.sph.core.sph_hydrostatic_balance.reference import sph_hydrostatic_balance
from neuron_sim.sph.boundary.sph_rotating_equilibrium.reference import sph_rotating_equilibrium
from neuron_sim.sph.boundary.sph_rotating_equilibrium.reference import sph_rotating_equilibrium as reference
from tests.support import compiled


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def check(actual, expected):
    expected = np.asarray(expected, dtype=np.float64)
    ratio = abs(actual.astype(np.float64) - expected) / (16 * np.finfo(actual.dtype).eps * (1 + abs(expected)))
    assert np.max(ratio, initial=0) <= 1, ratio


def pool(dtype):
    pos = np.array([[[0, 0, 0.5], [1, 0, 0], [0, 0.5, -0.25], [0.5, 0, 0]]], dtype)
    return dict(pos=pos, vel=np.zeros_like(pos), mass=np.ones((1, 4), dtype), valid=np.ones((1, 4), bool),
                density=np.full((1, 4), 2, dtype), pressure=np.array([[-5, 3, 2, 0]], dtype),
                reference_density=dtype(2), gravity=[0, 0, -4], free_surface=[0.5, 0, 0],
                smoothing_length=dtype(1.5), dt=dtype(0.125), omega=[0, 0, 2], frame_pos=[7, -3, 1],
                frame_quat=[1, 0, 0, 0], frame_vel=[0.25, 0, -0.5])


def test_binding(dtype):
    assert STAGES == () and BINDING.segment == sph_rotating_equilibrium.__name__
    assert BINDING.reads == tuple(inspect.signature(sph_rotating_equilibrium).parameters)
    data = pool(dtype)
    result = sph_rotating_equilibrium(*(data[key] for key in BINDING.reads))
    assert tuple(result) == BINDING.writes
    for value in result.values():
        if value.dtype.kind == 'f':
            assert value.dtype == dtype


def test_eccentric_reference(dtype):
    data = pool(dtype)
    result = sph_rotating_equilibrium(**data)
    np.testing.assert_array_equal(result['effective_potential'], [[2.5, -1.5, -1, 0]])
    np.testing.assert_array_equal(result['background_pressure'], data['pressure'])
    np.testing.assert_array_equal(result['centrifugal'], [[[0, 0, 0], [4, 0, 0], [0, 2, 0], [2, 0, 0]]])
    assert result['pair_valid'].all()
    for key in ('perturbation_pressure', 'pair_force', 'perturbation_force', 'acceleration', 'vel'):
        np.testing.assert_array_equal(result[key], 0)
    np.testing.assert_array_equal(result['pos'], data['pos'])


def test_no_double_centrifugal(dtype):
    data = pool(dtype)
    data['density'][0, 1] = 4
    data['density'][0, 2] = 1
    result = sph_rotating_equilibrium(**data)
    expected = np.array([[[0, 0, 0], [2, 0, -2], [0, -2, 4], [0, 0, 0]]])
    np.testing.assert_array_equal(result['buoyancy_acc'], expected)
    np.testing.assert_array_equal(result['vel'], expected / 8)
    np.testing.assert_array_equal(result['pos'], data['pos'] + expected / 64)


def test_coriolis_reversal(dtype):
    data = pool(dtype)
    data['vel'][:] = [1, 2, 3]
    forward = sph_rotating_equilibrium(**data)
    data['omega'] = [0, 0, -2]
    backward = sph_rotating_equilibrium(**data)
    for key in ('effective_potential', 'background_pressure', 'centrifugal'):
        np.testing.assert_array_equal(forward[key], backward[key])
    np.testing.assert_array_equal(forward['coriolis'], [[[8, -4, 0]] * 4])
    np.testing.assert_array_equal(backward['coriolis'], -forward['coriolis'])
    np.testing.assert_array_equal(forward['vel'], [[[2, 1.5, 3]] * 4])
    np.testing.assert_array_equal(backward['vel'], [[[0, 2.5, 3]] * 4])


def test_zero_spin(dtype):
    data = pool(dtype)
    data.update(omega=[0, 0, 0], gravity=[1, -2, -3])
    data['density'][0, 2] = 1.25
    data['vel'][0, 0] = [0.5, 1, 2]
    result = sph_rotating_equilibrium(**data)
    hydro = sph_hydrostatic_balance(**{key: data[key] for key in inspect.signature(sph_hydrostatic_balance).parameters})
    for key in hydro:
        np.testing.assert_array_equal(result[key], hydro[key])
    check(result['world_vel'], hydro['vel'].astype(float) + data['frame_vel'])


def test_zero_step_transport(dtype):
    data = pool(dtype)
    data.update(dt=0, frame_quat=[0.5, 0.5, 0.5, 0.5])
    data['vel'][0, 1] = [1, 2, 3]
    result = sph_rotating_equilibrium(**data)
    np.testing.assert_array_equal(result['pos'], data['pos'])
    np.testing.assert_array_equal(result['vel'], data['vel'])
    np.testing.assert_array_equal(result['world_vel'][0, 1], [3.25, 1, 3.5])
    np.testing.assert_array_equal(result['world_pos'][0, 1], [7, -2, 1])


def test_inactive(dtype):
    data = pool(dtype)
    data['valid'][0, 0] = False
    data['pos'][0, 0] = np.inf
    data['mass'][0, 1] = np.nan
    data['density'][0, 2] = -1
    data['pressure'][0, 3] = np.nan
    with np.errstate(all='raise'):
        result = sph_rotating_equilibrium(**data)
    np.testing.assert_array_equal(result['bad_mass'], [[False, True, False, False]])
    for key in ('pos', 'vel'):
        np.testing.assert_array_equal(result[key], data[key])
    for key in ('active', 'world_pos', 'world_vel', 'pair_valid', 'degree', 'acceleration', 'effective_potential'):
        np.testing.assert_array_equal(result[key], 0)


def test_isolated(dtype):
    data = pool(dtype)
    data.update(smoothing_length=0.25, gravity=[0, 0, 0])
    result = sph_rotating_equilibrium(**data)
    assert not result['pair_valid'].any()
    np.testing.assert_array_equal(result['acceleration'], 0)
    np.testing.assert_array_equal(result['background_pressure'], [[-1, 3, 0, 0]])


def test_pressure_impulse(dtype):
    data = pool(dtype)
    data.update(smoothing_length=1)
    data['valid'][0, 0] = False
    data['mass'][0, 2] = 0
    data['mass'][0, 3] = 2
    data['pressure'][0, 1] += 1
    result = sph_rotating_equilibrium(**data)
    impulse = 945 * (3 / 4)**2 / (32 * math.pi) / 4
    np.testing.assert_array_equal(result['active'], [[False, True, False, True]])
    np.testing.assert_array_equal(result['pair'][result['pair_valid']], [[1, 3]])
    np.testing.assert_array_equal(result['perturbation_pressure'], [[0, 1, 0, 0]])
    check(result['perturbation_force'], [[[0, 0, 0], [impulse, 0, 0], [0, 0, 0], [-impulse, 0, 0]]])
    check(result['vel'], [[[0, 0, 0], [impulse / 8, 0, 0], [0, 0, 0], [-impulse / 16, 0, 0]]])


def directed_reference(data, env):
    pos, vel, mass, density, pressure, gravity, surface, spin, origin, speed, quat = (
        data[key][env].astype(float) for key in ('pos', 'vel', 'mass', 'density', 'pressure', 'gravity',
                                                'free_surface', 'omega', 'frame_pos', 'frame_vel', 'frame_quat'))
    rho0 = float(data['reference_density'][env])
    radius = float(data['smoothing_length'])
    step = float(data['dt'][env])
    wx, wy, wz = spin
    skew = np.array([[0, -wz, wy], [wz, 0, -wx], [-wy, wx, 0]])
    outward = np.eye(3) * (spin @ spin) - np.outer(spin, spin)
    centrifugal = pos @ outward
    effective = gravity + centrifugal
    potential = np.array([(surface - point) @ (gravity + outward @ ((point + surface) / 2)) for point in pos])
    residual = pressure + rho0 * potential
    force = np.zeros_like(pos)
    pairs = []
    endpoints = []
    degree = np.zeros(len(pos), int)
    for first, point in enumerate(pos):
        for second, neighbor in enumerate(pos):
            delta = point - neighbor
            distance2 = delta @ delta
            if first == second or distance2 >= radius**2:
                continue
            degree[first] += 1
            slope = 945 * (radius**2 - distance2)**2 / (32 * math.pi * radius**9)
            term = residual[first] / density[first]**2 + residual[second] / density[second]**2
            contribution = slope * mass[first] * mass[second] * term * delta
            force[first] += contribution
            if first < second:
                pairs.append((first, second))
                endpoints.append([contribution, -contribution])
    buoyancy = effective * (1 - rho0 / density[:, None])
    coriolis = 2 * vel @ skew
    acc = buoyancy + coriolis + force / mass[:, None]
    end_vel = vel + step * acc
    end_pos = pos + step * end_vel
    mujoco.mju_quatIntegrate(quat, spin, step)
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, quat)
    rotation = matrix.reshape(3, 3)
    origin += step * speed
    return dict(effective_potential=potential, background_pressure=-rho0 * potential, perturbation_pressure=residual,
                centrifugal=centrifugal, effective_gravity=effective, buoyancy_acc=buoyancy, coriolis=coriolis,
                degree=degree, perturbation_force=force, acceleration=acc, pos=end_pos, vel=end_vel,
                frame_pos=origin, frame_quat=quat, world_pos=origin + end_pos @ rotation.T,
                world_vel=speed + (end_vel + end_pos @ skew.T) @ rotation.T), pairs, endpoints


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_directed_pressure_and_transport(dtype, nenv):
    rng = np.random.default_rng(690)

    def sample(*shape):
        return rng.uniform(-0.5, 0.5, (nenv, *shape)).astype(dtype)

    data = dict(pos=sample(6, 3), vel=sample(6, 3), mass=0.625 + sample(6) / 2,
                valid=np.ones((nenv, 6), bool), density=2 + sample(6), pressure=sample(6),
                reference_density=2 + sample(), gravity=sample(3), free_surface=sample(3),
                smoothing_length=dtype(1.125), dt=(sample() + 0.5) / 8, omega=sample(3),
                frame_pos=sample(3), frame_vel=sample(3), frame_quat=sample(4))
    data['frame_quat'] /= np.linalg.norm(data['frame_quat'], axis=1, keepdims=True)
    result = sph_rotating_equilibrium(**data)
    for env in range(nenv):
        expected, pairs, endpoints = directed_reference(data, env)
        mask = result['pair_valid'][env]
        np.testing.assert_array_equal(mask, np.arange(len(mask)) < len(pairs))
        np.testing.assert_array_equal(result['pair'][env, mask], pairs)
        np.testing.assert_array_equal(result['pair_force'][env, ~mask], 0)
        check(result['pair_force'][env, mask], endpoints)
        np.testing.assert_array_equal(result['degree'][env], expected.pop('degree'))
        for key, value in expected.items():
            check(result[key][env], value)


def _scene(mode, nenv):
    rng = np.random.default_rng(169)
    count = 1 if mode == 'single' else 4
    shape = nenv, count
    pos = rng.uniform(-.55, .55, (*shape, 3)).astype('f')
    state = dict(pos=pos, vel=rng.uniform(-.4, .4, pos.shape).astype('f'), valid=np.ones(shape, bool),
                 mass=rng.uniform(.5, 1.5, shape).astype('f'), density=rng.uniform(1.5, 3, shape).astype('f'),
                 pressure=rng.uniform(-2, 2, shape).astype('f'), reference_density=rng.uniform(1, 2, nenv).astype('f'),
                 gravity=[.25, -.5, -2], free_surface=[.5, .25, 0], smoothing_length=np.float32(1.25),
                 dt=rng.uniform(.01, .08, nenv).astype('f'), omega=rng.uniform(-1, 1, (nenv, 3)).astype('f'),
                 frame_pos=rng.normal(size=(nenv, 3)).astype('f'), frame_vel=[.25, -.5, .75],
                 frame_quat=rng.normal(size=(nenv, 4)).astype('f'))
    if mode in ('equilibrium', 'perturb', 'reverse'):
        pos[:] = [[0, 0, .5], [1, 0, 0], [0, .5, -.25], [.5, 0, 0]]
        state.update(gravity=[0, 0, -4], free_surface=[.5, 0, 0], omega=[0, 0, 2], reference_density=2,
                     smoothing_length=1.5, frame_quat=[1, 0, 0, 0], dt=.125)
        state['density'].fill(2)
        state['pressure'][:] = [-5, 3, 2, 0]
        state['vel'].fill(0)
        if mode == 'perturb':
            state['pressure'][:, 1] += .75
            state['density'][:, 2] = 1
        if mode == 'reverse':
            state['vel'][:] = [1, 2, 3]
    elif mode == 'zero':
        state['omega'] = [0, 0, 0]
    elif mode == 'invalid':
        state['mass'][:3, 0] = [0, np.inf, np.nan]
        state['density'][1, 1] = -1
        state['vel'][2, 3, 0] = np.nan
        state['pos'][3, 0, 1] = np.inf
        state['pressure'][4, 1] = np.nan
        state['valid'][-1] = False
    elif mode == 'sparse':
        pos[:] = [[0, 0, 0], [2, 0, 0], [.2, 0, 0], [2, 0, 0]]
        state['smoothing_length'] = 1
        state['dt'][::2] = 0
    elif mode == 'tail':
        state['valid'][:] = rng.random(shape) > .2
        state['valid'][-1] = True
        state['mass'][127, 2] = -1
        state['valid'][127, 2] = True
        state['free_surface'] = rng.uniform(-.5, .5, (nenv, 3)).astype('f')
    return state


def _execute(leaf, state, backend, folder):
    from neuron_sim.sph.boundary.sph_rotating_equilibrium import kernel
    from tests.support.kernel_contract_checks import simulator_only

    data = kernel.prepare(**state)
    batches = []
    for index, args in enumerate(leaf.batches(data)):
        if backend == 'nki':
            with simulator_only():
                result = leaf.simulate_batch(*args)
        else:
            tools = compiled.namespace()
            path = folder / str(index)
            path.mkdir(parents=True)
            neff, result = tools['compile_trn2'](leaf.function, *args, artifacts_dir=str(path), simulate_compiled=True)
            assert neff and Path(neff).stat().st_size > 0
        for name, tile in zip(leaf.output_names, result, strict=True):
            assert tile.shape[:2] == (128, leaf.G)
            if name in ('active', 'bad_mass', 'pair_valid'):
                assert tile.dtype == np.int32 and np.isin(tile, [0, 1]).all()
            else:
                assert tile.dtype == (np.int32 if name in ('pair', 'degree') else np.float32)
        batches.append(result)
    assert len(batches) == (data.nenv + 127) // 128
    return kernel.unpack(leaf, data, batches)


def _check(actual, expected, state):
    assert tuple(actual) == tuple(expected) == BINDING.writes
    peak = (0., '')
    for name, target in expected.items():
        got = actual[name]
        assert got.shape == target.shape and got.dtype == target.dtype
        if target.dtype.kind != 'f':
            assert_array_equal(got, target, err_msg=name)
            continue
        assert target.dtype == np.float32
        finite = np.isfinite(target)
        assert_array_equal(got[~finite], target[~finite], err_msg=name)
        assert np.isfinite(got[finite]).all(), name
        wanted = target[finite].astype('d')
        ratio = abs(got[finite] - wanted) / (16 * np.finfo('f').eps * (1 + abs(wanted)))
        peak = max(peak, (ratio.max(initial=0.), name))
        if name in ('pos', 'vel'):
            frozen = ~expected['active'] | (np.broadcast_to(state['dt'], (len(target),))[:, None] == 0)
            assert_array_equal(got[frozen].view('u4'), target[frozen].view('u4'))
        elif name == 'pair_force':
            assert_array_equal(got[~expected['pair_valid']], 0)
            assert_array_equal(got[:, :, 0], -got[:, :, 1])
        elif name not in ('frame_pos', 'frame_quat'):
            assert_array_equal(got[~expected['active']], 0, err_msg=name)
    assert peak[0] <= 1, peak


@pytest.mark.parametrize('backend', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('mode,nenv', [('equilibrium', 1), ('reverse', 7), ('perturb', 1), ('zero', 7),
                                       ('origins', 7), ('sparse', 7), ('invalid', 7), ('tail', 129), ('single', 1)])
def test_step(mode, nenv, backend, tmp_path):
    from neuron_sim.runtime.conv import CAPACITY
    from neuron_sim.sph.boundary.sph_rotating_equilibrium import kernel

    state = _scene(mode, nenv)
    leaf = kernel.build(state['mass'].shape[1])
    assert (leaf.reads, leaf.writes) == (BINDING.reads, BINDING.writes)
    assert 0 < leaf.sbuf_peak <= CAPACITY
    actual = _execute(leaf, state, backend, tmp_path / 'first')
    _check(actual, reference(**state), state)
    if mode == 'equilibrium':
        assert actual['pair_valid'].all()
        assert_array_equal(actual['background_pressure'], state['pressure'])
        for name in ('perturbation_pressure', 'pair_force', 'perturbation_force', 'acceleration', 'vel'):
            assert_array_equal(actual[name], 0, err_msg=name)
        assert_array_equal(actual['pos'], state['pos'])
    elif mode == 'perturb':
        assert actual['pair_force'].any() and actual['buoyancy_acc'].any()
    elif mode == 'sparse':
        assert_array_equal(actual['pair'][0], [[0, 2], [1, 3], [-1, -1], [-1, -1], [-1, -1], [-1, -1]])
    elif mode in ('reverse', 'origins'):
        if mode == 'reverse':
            state['omega'] = [0, 0, -2]
        else:
            state['frame_pos'] += [1, -2, 3]
            state['omega'] *= .5
            state['pos'][:, 0] += [.25, .5, 0]
        changed = _execute(leaf, state, backend, tmp_path / 'changed')
        _check(changed, reference(**state), state)
        if mode == 'reverse':
            assert_array_equal(changed['coriolis'], -actual['coriolis'])
            assert_array_equal(changed['background_pressure'], actual['background_pressure'])
        else:
            assert not np.array_equal(changed['background_pressure'], actual['background_pressure'])
