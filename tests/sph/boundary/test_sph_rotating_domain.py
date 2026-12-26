"""World-coordinate references for transport and pressure in moving domains.

Compare every physical launch with the float32 reference state.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.sph.boundary.sph_rotating_domain.reference import sph_rotating_domain
from neuron_sim.sph.boundary.sph_rotating_domain.reference import sph_rotating_domain as reference
from tests.support import compiled as compiled_support


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def check(actual, expected, dtype):
    assert actual.dtype == dtype
    expected = np.asarray(expected, dtype=np.float64)
    assert actual.shape == expected.shape
    error = np.abs(actual.astype(np.float64) - expected)
    ratio = np.max(error / (16 * np.finfo(dtype).eps * (1 + np.abs(expected))), initial=0)
    assert ratio <= 1


def scene(dtype, nenv=1, count=1):
    shape = (nenv, count)
    return dict(pos=np.zeros((*shape, 3), dtype), vel=np.zeros((*shape, 3), dtype),
                mass=np.ones(shape, dtype), valid=np.ones(shape, bool),
                frame_pos=[1, -2, 0.5], frame_quat=[1, 0, 0, 0], frame_vel=[0.25, -0.5, 0],
                frame_acc=[0, 0, 0], omega=[0, 0, 0], alpha=[0, 0, 0],
                smoothing_length=1, reference_density=1, pressure_coefficient=0.25,
                external_force=0, dt=0.125, eos='linear')


def advance(state):
    result = sph_rotating_domain(**state)
    for name in ('pos', 'vel', 'frame_pos', 'frame_quat', 'frame_vel', 'omega'):
        state[name] = result[name]
    return result


@pytest.mark.parametrize('spin', [-2, 0, 1.5])
@pytest.mark.parametrize('stationary', [True, False])
def test_free_world_line(dtype, spin, stationary):
    state = scene(dtype)
    state['omega'] = [0, 0, spin]
    state['pos'][0, 0] = [0.5, -0.25, 0.125]
    if not stationary:
        state['vel'][0, 0] = [-0.25, 0.5, 0.25]
    initial = state['pos'].astype(float)
    velocity = state['vel'].astype(float) + [0.25 * spin, 0.5 * spin, 0]
    for index in range(1, 6):
        result = advance(state)
        time = index * 0.125
        cosine, sine = np.cos(spin * time), np.sin(spin * time)
        matrix = np.array([[cosine, -sine, 0], [sine, cosine, 0], [0, 0, 1]])
        offset = (initial + time * velocity) @ matrix
        check(result['pos'], offset, dtype)
        check(result['vel'], velocity @ matrix - np.cross([0, 0, spin], offset), dtype)
        check(result['world_vel'], velocity + [0.25, -0.5, 0], dtype)
        check(result['world_pos'], initial + [1, -2, 0.5] + time * (velocity + [0.25, -0.5, 0]), dtype)
        if index == 1:
            check(result['centrifugal'], initial * [spin**2, spin**2, 0], dtype)
            expected = [0, 0, 0] if stationary else [spin, 0.5 * spin, 0]
            check(result['coriolis'], [[expected]], dtype)


def test_missing_coriolis_counterexample(dtype):
    state = scene(dtype)
    state['omega'] = [0, 0, 2]
    state['vel'][0, 0] = [1, 0, 0]
    result = advance(state)
    check(result['relative_acc'], [[[0, -4, 0]]], dtype)
    check(result['world_vel'], [[[1.25, -0.5, 0]]], dtype)
    without_coriolis = -0.5 + 4 * state['dt']
    assert result['world_vel'][0, 0, 1] != without_coriolis


def test_accelerating_origin(dtype):
    state = scene(dtype)
    state['frame_quat'] = [0.5, 0.5, 0.5, 0.5]
    state['frame_acc'] = [2, -1, 0.5]
    for index in range(1, 7):
        result = advance(state)
        time = index / 8
        local = np.array([[[1, -0.5, -2]]])
        check(result['translation'], local, dtype)
        check(result['pos'], 0.5 * time**2 * local, dtype)
        check(result['vel'], time * local, dtype)
        check(result['world_pos'], [[[1 + time / 4, -2 - time / 2, 0.5]]], dtype)
        check(result['world_vel'], [[[0.25, -0.5, 0]]], dtype)


def test_angular_acceleration_from_rest(dtype):
    state = scene(dtype)
    state['alpha'] = [0, 0, -2]
    state['pos'][0, 0] = [1, 0, 0]
    for index in range(1, 5):
        result = advance(state)
        time = index / 8
        cosine, sine = np.cos(time**2), np.sin(time**2)
        check(result['pos'], [[[cosine, sine, 0]]], dtype)
        check(result['vel'], [[[-2 * time * sine, 2 * time * cosine, 0]]], dtype)
        check(result['world_pos'], [[[2 + time / 4, -2 - time / 2, 0.5]]], dtype)
        if index == 1:
            check(result['euler'], [[[0, 2, 0]]], dtype)


def matrix(quat):
    flat = np.empty(9)
    mujoco.mju_quat2Mat(flat, quat)
    return flat.reshape(3, 3)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_mixed_pressure_world_step(dtype, nenv):
    state = scene(dtype, nenv, 2)
    rng = np.random.default_rng(56)
    for name in ('frame_pos', 'frame_vel', 'frame_acc', 'omega', 'alpha'):
        state[name] = rng.uniform(-0.5, 0.5, (nenv, 3)).astype(dtype)
    state['omega'][1::3] = 0
    state['alpha'][1::3] = 0
    state['frame_acc'][1::3] = 0
    state['frame_quat'] = np.array([[0.5, -0.5, 0.5, 0.5], [1, 0, 0, 0]], dtype)[np.arange(nenv) % 2]
    state['dt'] = rng.uniform(0.01, 0.2, nenv).astype(dtype)
    state['pos'][:, 0] = [-0.25, 0.125, 0]
    state['pos'][:, 1] = [0.25, -0.125, 0.25]
    state['pos'][2::3, 1, 0] = 1.25
    state['vel'] = rng.uniform(-0.5, 0.5, (nenv, 2, 3)).astype(dtype)
    state['external_force'] = rng.uniform(-1, 1, (nenv, 2, 3)).astype(dtype)
    state['mass'][:, 1] = 1.5
    result = sph_rotating_domain(**state)
    np.testing.assert_array_equal(result['pair_valid'][:, 0], np.arange(nenv) % 3 != 2)
    for env in range(nenv):
        def field(name, env=env):
            return state[name][env].astype(float)

        quat = field('frame_quat')
        basis = matrix(quat)
        time = field('dt')
        spin, alpha = field('omega'), field('alpha')
        mujoco.mju_quatIntegrate(quat, spin + 0.5 * time * alpha, time)
        end_basis = matrix(quat)
        origin = field('frame_pos') + time * field('frame_vel') + time**2 * field('frame_acc') / 2
        speed = field('frame_vel') + time * field('frame_acc')
        end_spin = spin + time * alpha
        offset, relative, mass = field('pos'), field('vel'), field('mass')
        world = field('frame_pos') + offset @ basis.T
        velocity = field('frame_vel') + relative @ basis.T + np.cross(basis @ spin, world - field('frame_pos'))
        separation = world[0] - world[1]
        kernel = 315 / (64 * np.pi)
        radial = max(0, 1 - separation @ separation)
        density = kernel * (mass + radial**3 * mass[::-1])
        pressure = (density - 1) / 4
        strength = 6 * kernel * radial**2 * mass.prod() * np.sum(pressure / density**2)
        force = np.array([strength * separation, -strength * separation])
        total = force + field('external_force')
        velocity += time * total / mass[:, None]
        world += time * velocity
        local = (world - origin) @ end_basis
        acceleration = ((total / mass[:, None] - field('frame_acc')) @ basis
                        + (spin @ spin) * offset - np.outer(offset @ spin, spin)
                        + 2 * np.cross(relative, spin) + np.cross(offset, alpha))
        expected = dict(frame_pos=origin, frame_vel=speed, omega=end_spin, frame_quat=quat,
                        density=density, pressure=pressure, force=force @ basis, total_force=total @ basis,
                        world_pos=world, world_vel=velocity, pos=local, euler=np.cross(offset, alpha),
                        vel=(velocity - speed) @ end_basis - np.cross(end_spin, local), relative_acc=acceleration)
        for name, value in expected.items():
            check(result[name][env], value, dtype)


def test_full_neighborhood(dtype):
    state = scene(dtype, count=3)
    state['pos'][0, :, 0] = [-0.25, 0, 0.25]
    state['omega'] = [0, 0, 1]
    result = advance(state)
    np.testing.assert_array_equal(result['pair_valid'], [[True, True, True]])
    np.testing.assert_array_equal(result['count'], [[2, 2, 2]])
    scale = 315 / (64 * np.pi)
    near, far = 1 - 0.25**2, 1 - 0.5**2
    outer = scale * (1 + near**3 + far**3)
    center = scale * (1 + 2 * near**3)
    check(result['density'], [[outer, center, outer]], dtype)
    edge_term = (outer - 1) / (4 * outer**2)
    mid_term = (center - 1) / (4 * center**2)
    outward = 6 * scale * (0.25 * near**2 * (edge_term + mid_term) + far**2 * edge_term)
    check(result['force'][0, :, 0], [-outward, 0, outward], dtype)
    check(result['world_vel'][0, :, 0], [0.25 - outward / 8, 0.25, 0.25 + outward / 8], dtype)


def test_crossing_rebuilds_pressure(dtype):
    state = scene(dtype, count=2)
    state['pos'][0, 1, 0] = 1.125
    state['vel'][0, 1, 0] = -2
    state['omega'] = [1, 0, 0]
    first = advance(state)
    np.testing.assert_array_equal(first['pair_valid'], [[False]])
    second = advance(state)
    np.testing.assert_array_equal(second['pair_valid'], [[True]])
    radial = 1 - 0.875**2
    scale = 315 / (64 * np.pi)
    density = scale * (1 + radial**3)
    impulse = 0.125 * 3 * scale * radial**2 * 0.875 * (density - 1) / density**2
    check(second['world_vel'][0, :, 0], [0.25 - impulse, -1.75 + impulse], dtype)


def test_inactive_and_zero_step(dtype):
    state = scene(dtype, 2, 5)
    state['dt'] = [0, 0.25]
    state['omega'] = [1, -2, 3]
    state['mass'][:] = [1, 0, np.nan, -1, 2]
    state['valid'][:, -1] = False
    state['pos'][:] = [1, -2, 3]
    state['vel'][:] = [3, 4, 5]
    result = sph_rotating_domain(**state)
    np.testing.assert_array_equal(result['bad_mass'], [[False, True, True, True, False]] * 2)
    assert not result['pair_valid'].any()
    for name in ('pos', 'vel'):
        np.testing.assert_array_equal(result[name][0], state[name][0])
        np.testing.assert_array_equal(result[name][:, 1:], state[name][:, 1:])
    for name in ('world_pos', 'world_vel', 'relative_acc', 'density', 'force'):
        np.testing.assert_array_equal(result[name][:, 1:], 0)
    check(result['world_pos'][0, 0], [2, -4, 3.5], dtype)
    check(result['world_vel'][0, 0], [3.25, 3.5, 5], dtype)


TOL = 16 * np.finfo(np.float32).eps


def _case(kind):
    nenv = {'tail': 129, 'inactive': 7, 'reverse': 7}.get(kind, 1)
    count = 1 if kind == 'translation' else 4
    shape = (nenv, count)
    index = np.arange(nenv, dtype=np.float32)
    points = np.array([[.25, -.5, .125], [.625, -.25, 0], [.25, -.25, .375], [1.75, .25, .5]], np.float32)
    pos = np.tile(points[:count], (nenv, 1, 1))
    vel = np.zeros_like(pos)
    vel[..., 0] = .25
    vel[:, 0, 1] = -.375
    mass = np.ones(shape, np.float32)
    mass[:, -1] = 1.5
    valid = np.ones(shape, bool)
    state = dict(pos=pos, vel=vel, mass=mass, valid=valid, frame_pos=[3, -2, .75], frame_vel=[-.5, .25, 1],
                 frame_quat=[.5, -.5, .5, .5], frame_acc=[.5, -1, .25], omega=[.5, -.25, 1.5],
                 alpha=[-.25, .125, .75], smoothing_length=1., reference_density=2.,
                 pressure_coefficient=.375, external_force=[.125, -.75, .25], dt=.0625, eos='linear')
    if kind == 'translation':
        state.update(omega=np.zeros(3), alpha=np.zeros(3), external_force=0.)
    elif kind == 'reverse':
        state.update(omega=(index[:, None] - 3) * [.5, -.25, 1], alpha=np.zeros(3))
        vel.fill(0)
    elif kind == 'angular':
        state.update(omega=np.zeros(3), alpha=[1, -2, .75], frame_quat=[2, 1, 0, -1])
    elif kind == 'relative':
        pos[0, 3] = pos[0, 0]
        vel[0, 1] = [-1, .75, -.375]
        state.update(pressure_coefficient=[.25, .5, .75, 1], reference_density=[1, 2, 5, 7])
    elif kind == 'inactive':
        valid[0, 0] = False
        pos[0, 0] = np.nan
        vel[0, 0] = np.inf
        mass[1:5, 1] = [np.nan, np.inf, -1, 0]
        valid[5] = False
        state['dt'] = (6 - index) / 64
    elif kind == 'tail':
        pos[:, 1, 0] += index / 128
        valid[1::3, 2] = False
        state.update(frame_pos=index[:, None] * [.125, -.25, .375], frame_quat=np.column_stack(
            (np.ones_like(index), index / 256, -index / 512, index / 1024)), dt=index / 1024,
            omega=index[:, None] * [.01, -.005, .012], external_force=pos * .25, smoothing_length=.93)
    elif kind == 'crossing':
        pos[0, 1] = pos[0, 0] + [1.125, 0, 0]
        vel[0, 1, 0] = -4
    return state


def _compare(actual, expected, state):
    assert actual.keys() == expected.keys()
    pos = state['pos']
    distance2 = ((pos[:, :, None] - pos[:, None]) ** 2).sum(axis=-1)
    cutoff = np.float32(state['smoothing_length']) ** 2
    near = np.count_nonzero(abs(distance2 - cutoff) < TOL * (cutoff + 1))
    assert near * 100 <= distance2.size
    worst = (0., '')
    for name, target in expected.items():
        value = actual[name]
        assert value.shape == target.shape and value.dtype == target.dtype, name
        if target.dtype.kind != 'f':
            np.testing.assert_array_equal(value, target, err_msg=name)
            continue
        finite = np.isfinite(target)
        np.testing.assert_array_equal(value[~finite], target[~finite], err_msg=name)
        truth = target[finite].astype(np.float64)
        error = abs(value[finite] - truth) / (TOL * (abs(truth) + 1))
        ratio = float(error.max(initial=0.))
        assert ratio <= 1, (name, ratio)
        worst = max(worst, (ratio, name))
    frozen = ~state['valid'] | expected['bad_mass'] | (np.asarray(state['dt']).reshape(-1, 1) == 0)
    for name in ('pos', 'vel'):
        np.testing.assert_array_equal(actual[name][frozen], state[name][frozen])


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def backend(request, tmp_path, monkeypatch):
    if request.param == 'nki':
        return lambda leaf, args: leaf.simulate_batch(*args)
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    compiler = compiled_support.fresh()

    def compiled(leaf, args):
        folder = tmp_path / str(len(list(tmp_path.iterdir())))
        folder.mkdir()
        neff, outputs = compiler.compile_trn2(leaf.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        counts = compiler.instruction_counts(folder)
        assert Path(neff).stat().st_size > 0 and counts['RECIPROCAL'] > 0 and counts['TENSOR_TENSOR'] > 0
        return outputs

    return compiled


@pytest.mark.simulator
@pytest.mark.parametrize('kind', ['translation', 'reverse', 'angular', 'relative', 'inactive', 'tail', 'crossing'])
def test_rotating_domain(backend, kind):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sph.boundary.sph_rotating_domain import kernel as domain

    state = _case(kind)
    leaf = domain.build(state['mass'].shape[1])
    assert 0 < leaf.sbuf_peak <= _conv.CAPACITY

    def launch(*args):
        outputs = backend(leaf, args)
        for name, output in zip(leaf.writes, outputs, strict=True):
            if name in ('bad_mass', 'neighbor_valid', 'pair_valid'):
                assert output.dtype == np.int32 and np.isin(output, [0, 1]).all()
            else:
                assert output.dtype == (np.int32 if name in ('pair', 'count') else np.float32)
        return outputs

    for step in range(2 if kind == 'crossing' else 1):
        result = domain._run(domain.pack(**state), leaf, launch)
        _compare(result, reference(**state), state)
        if kind == 'crossing':
            assert result['pair_valid'][0, 0] == bool(step)
            for name in ('pos', 'vel', 'frame_pos', 'frame_vel', 'frame_quat', 'omega'):
                state[name] = result[name]


@pytest.mark.simulator
def test_nki_reference_point():
    from neuron_sim.sph.boundary.sph_rotating_domain import kernel as domain

    state = _case('relative')
    actual = domain.sph_rotating_domain(**state, G=2)
    _compare(actual, reference(**state), state)
    state['frame_pos'] = [-12, 7, 3]
    shifted = domain.sph_rotating_domain(**state, G=2)
    _compare(shifted, reference(**state), state)
    for name in ('centrifugal', 'euler', 'world_vel'):
        np.testing.assert_array_equal(actual[name], shifted[name])
