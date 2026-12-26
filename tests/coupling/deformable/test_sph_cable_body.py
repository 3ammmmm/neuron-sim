"""Replay every SPH, cable and rigid anchor step exit from physical NKI and trn2 batches.

Closed force balances and independent one-edge rigid motion replay.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.coupling.deformable.sph_cable_body.reference import run as reference
from neuron_sim.coupling.deformable.sph_cable_body.reference import run


def kernel_scene(count):
    def batch(values):
        return np.repeat(np.array([values], np.float32), count, axis=0)

    return dict(pos=batch([[.35, .1, 0], [.9, -.1, .2], [1.7, .4, -.2]]),
                vel=batch([[.6, 1, -.3], [-.3, .7, .2], [.2, -.4, .1]]),
                mass=batch([1, 2, .7]), density=batch([.9, 1.5, 1]), valid=np.ones((count, 3), bool),
                position=batch([[9, 8, 7], [1, .1, 0], [2, .5, -.2]]),
                velocity=batch([[6, 5, 4], [.2, -.1, .05], [.1, .1, -.1]]),
                inv_mass=batch([0, .7, .4]), edges=np.array([[0, 1], [1, 2]]),
                rest_length=[.8, 1.2], stiffness=[1.5, 2], damping=[.1, .3], smoothing_length=1.25,
                axial_drag=[.7, .9], transverse_drag=[1.4, .8], fraction=[.35, .6],
                body_id=np.tile([0, -1, -1], (count, 1)), anchor=[[1, 0, 0], [0, 0, 0], [1, -.4, 1.5]],
                xpos=batch([[0, -1, 0]]), xquat=batch([[.5, .5, .5, .5]]),
                body_velocity=batch([[.1, -.1, .2]]), omega=batch([[.2, -.05, .1]]), body_mass=batch([3]),
                inertia=np.array([[2, .2, -.1], [.2, 3, .15], [-.1, .15, 4]], np.float32),
                dt=np.linspace(.0125, .025, count, dtype=np.float32))


def launch(program, inputs, level, folder):
    from neuron_sim.coupling.deformable.sph_cable_body import kernel as step
    from tests.support.kernel_contract_checks import simulator_only

    data = step.pack(**inputs)
    if level == 'nki':
        with simulator_only():
            return step.unpack(program.simulate(data))
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        patch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        from tests.support import compiled

        chunks = {name: [] for name in program.writes}
        for index, batch in enumerate(program.batches(data)):
            artifacts = folder / str(index)
            artifacts.mkdir(parents=True)
            neff, outputs = compiled.compile_trn2(program.function, *batch, artifacts_dir=str(artifacts),
                                                  simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            for name, value in zip(program.writes, outputs, strict=True):
                tail = getattr(data, name).shape[1:]
                chunks[name].append(value.reshape(128 * program.G, *tail))
        return step.unpack(data.replace(**{name: np.concatenate(parts)[:data.nenv] for name, parts in chunks.items()}))


def kernel_check(actual, expected):
    peak = (0., '')
    for prefix, result, target in (('', actual, expected), ('body.', actual.body, expected.body)):
        assert result._fields == target._fields
        for name in target._fields:
            if name == 'body':
                continue
            got, want = getattr(result, name), getattr(target, name)
            assert got.dtype == want.dtype == np.float32 and got.shape == want.shape
            finite = np.isfinite(want)
            np.testing.assert_array_equal(got[~finite], want[~finite])
            ref = want[finite].astype(np.float64)
            ratio = abs(got[finite] - ref) / (16 * np.finfo(np.float32).eps * (1 + abs(ref)))
            assert np.all(ratio <= 1), (prefix + name, ratio.max(), ratio.argmax())
            peak = max(peak, (ratio.max(initial=0.), prefix + name))


def advance(inputs, state):
    return dict(inputs, pos=state.pos, vel=state.vel, position=state.position, velocity=state.velocity,
                xpos=state.body.xpos, xquat=state.body.xquat, body_velocity=state.body.velocity, omega=state.body.omega)


def exact(got, want):
    np.testing.assert_array_equal(got.view(np.uint32), want.view(np.uint32))


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case', ['shared', 'empty', 'masks', 'fixed', 'two_ends', 'degenerate',
                                  'reverse', 'continuous', 'tail', 'owners'])
def test_step(level, case, tmp_path):
    from neuron_sim.coupling.deformable.sph_cable_body import kernel as step

    count = {'shared': 1, 'tail': 129}.get(case, 7)
    inputs = kernel_scene(count)
    if case == 'empty':
        inputs['pos'] += 8
    elif case == 'masks':
        inputs['valid'][::2, 0] = False
        inputs['density'][1::2, 1] = 0
        inputs['pos'][0, 0] = np.nan
        inputs['node_valid'] = np.ones((count, 3), bool)
        inputs['node_valid'][::2, 2] = False
        inputs['edge_valid'] = np.ones((count, 2), bool)
        inputs['edge_valid'][1::2, 0] = False
        inputs['body_id'][1::2, 0] = -1
    elif case == 'fixed':
        inputs.update(body_fixed=True, fixed=[False, True, False])
        inputs['inv_mass'][:, 2] = 0
    elif case == 'two_ends':
        inputs['body_id'][:, 2] = 0
    elif case == 'owners':
        for name in ('xpos', 'xquat', 'omega', 'body_velocity', 'body_mass'):
            inputs[name] = np.repeat(inputs[name], 2, axis=1)
        inputs['xpos'][:, 1] = [.5, -.75, .2]
        inputs['xquat'][:, 1] = [.8, 0, .6, 0]
        inputs['body_mass'][::2, 1] = 0
        inputs['body_id'][:, 2] = 1
        inputs['body_id'][1::2] = [1, -1, 0]
    elif case == 'degenerate':
        inputs['position'][:, 2] = inputs['position'][:, 1]
    elif case == 'tail':
        inputs['position'][:, 1, 2] = np.linspace(-.2, .2, count)
        inputs['vel'][-1] *= -1
        inputs['body_id'][-1, 2] = 0
    program = step.build(3, 3, inputs['edges'], inputs['xpos'].shape[1])
    expected = reference(**inputs)
    actual = launch(program, inputs, level, tmp_path / 'first')
    kernel_check(actual, expected)
    if case == 'shared':
        assert np.all(np.linalg.norm(actual.segment_force, axis=-1) > 0)
        assert np.any(actual.body_torque) and np.any(actual.drag_force[:, 1])
        for field in ('body_force', 'body_torque', 'particle_force', 'reaction'):
            with pytest.raises(AssertionError, match=field):
                kernel_check(actual._replace(**{field: np.zeros_like(getattr(actual, field))}), expected)
    elif case == 'empty':
        for value in (actual.fluid_vel, actual.segment_force, actual.particle_force, actual.drag_force):
            np.testing.assert_array_equal(value, 0)
        exact(actual.vel, inputs['vel'])
    elif case == 'fixed':
        for name in ('position', 'velocity'):
            exact(getattr(actual, name)[:, 1:], inputs[name][:, 1:])
        for name in ('velocity', 'omega', 'xpos', 'xquat', 'inv_mass', 'inv_inertia'):
            exact(getattr(actual.body, name), getattr(expected.body, name))
    elif case == 'masks':
        for name in ('pos', 'vel'):
            disabled = ~inputs['valid'] | (inputs['density'] == 0)
            exact(getattr(actual, name)[disabled], inputs[name][disabled])
        for name in ('position', 'velocity'):
            exact(getattr(actual, name)[~inputs['node_valid']], inputs[name][~inputs['node_valid']])
    elif case == 'continuous':
        second = launch(program, advance(inputs, actual), level, tmp_path / 'second')
        kernel_check(second, reference(**advance(inputs, expected)))
        assert np.any(second.sample_pos != actual.sample_pos)
    elif case == 'reverse':
        inputs['position'][:, 1] *= -1
        inputs['position'][:, 2] = [-1.2, 1, .2]
        moved = launch(program, inputs, level, tmp_path / 'moved')
        target = reference(**inputs)
        kernel_check(moved, target)
        assert np.all(moved.tangent[:, 0, 0] < 0) and np.any(moved.particle_force != actual.particle_force)
        with pytest.raises(AssertionError, match='sample_pos'):
            kernel_check(moved._replace(sample_pos=actual.sample_pos), target)
    elif case == 'tail':
        assert not np.array_equal(actual.body_force[-1], actual.body_force[0])
    elif case == 'owners':
        for name in ('velocity', 'omega', 'xpos', 'xquat', 'inv_mass', 'inv_inertia'):
            exact(getattr(actual.body, name)[::2, 1], getattr(expected.body, name)[::2, 1])


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def check(actual, expected):
    expected = np.asarray(expected, dtype=float)
    assert actual.shape == expected.shape
    ratio = abs(actual.astype(float) - expected) / (16 * np.finfo(actual.dtype).eps * (1 + abs(expected)))
    assert np.all(ratio <= 1), ratio


def scene(dtype, count=1):
    def batch(value):
        return np.repeat(np.array([value], dtype=dtype), count, axis=0)

    return dict(pos=batch([[0.5, 0, 0]]), vel=batch([[1, 2, 0]]), mass=batch([2]), density=batch([1]), valid=True,
                position=batch([[7, 8, 9], [2, 0, 0]]), velocity=batch([[8, 9, 7], [0, 0, 0]]),
                inv_mass=0.5, edges=np.array([[0, 1]]), rest_length=1, stiffness=2, damping=0.5,
                smoothing_length=1, axial_drag=2, transverse_drag=3, fraction=0.25,
                body_id=[0, -1], anchor=[1, 0, 0], xpos=batch([[0, -1, 0]]), xquat=batch([[0.5]*4]),
                body_velocity=batch([[0, 0, 0]]), omega=batch([[0, 0, 0]]), body_mass=batch([4]),
                inertia=np.diag(np.array([2, 4, 8], dtype=dtype)), dt=batch(0.125))


def test_single_segment(dtype):
    data = scene(dtype)
    for value in data.values():
        if isinstance(value, np.ndarray):
            value.flags.writeable = False
    out = run(**data)
    for value in (*out[:-1], *out.body):
        assert value.dtype == dtype
    check(out.sample_pos, [[[0.5, 0, 0]]])
    check(out.sample_vel, [[[0, 0, 0]]])
    check(out.fluid_vel, [[[1, 2, 0]]])
    check(out.segment_force, [[[4, 12, 0]]])
    check(out.particle_force, [[[-4, -12, 0]]])
    check(out.drag_force, [[[3, 9, 0], [1, 3, 0]]])
    check(out.tension, [[2]])
    check(out.node_force, [[[5, 9, 0], [-1, 3, 0]]])
    check(out.reaction, [[[-5, -9, 0], [0, 0, 0]]])
    check(out.vel, [[[0.75, 1.25, 0]]])
    check(out.pos, [[[0.59375, 0.15625, 0]]])
    check(out.velocity[0, 1], [-1/16, 3/16, 0])
    check(out.position[0, 1], [2-1/128, 3/128, 0])
    check(out.body_force, [[[5, 9, 0]]])
    check(out.body_torque, [[[0, 0, -5]]])
    check(out.body.velocity, [[[5/32, 9/32, 0]]])
    check(out.body.omega, [[[0, 0, -5/32]]])


def test_oblique(dtype):
    data = scene(dtype)
    data['position'][0, 1] = [3, 4, 0]
    data['pos'][0, 0] = [0.75, 1, 0]
    data['vel'][0, 0] = [1, 0, 1]
    out = run(**data)
    check(out.tangent, [[[0.6, 0.8, 0]]])
    check(out.segment_force, [[[13.2, -2.4, 15]]])
    check(out.body_force, [[[14.7, 4.6, 11.25]]])
    check(out.body_torque, [[[11.25, 0, -14.7]]])


def test_shared_node_and_same_body(dtype):
    data = scene(dtype)
    data.update(position=np.array([[[0, 0, 0], [2, 0, 0], [0, 0, 0]]], dtype), velocity=np.zeros((1, 3, 3), dtype),
                edges=np.array([[0, 1], [1, 2]]), body_id=[0, -1, 0], anchor=[[1, 0, 0], [0]*3, [3, 0, 2]],
                pos=np.array([[[0.5, 0, 0], [2, 1.5, 0]]], dtype), vel=np.array([[[1, 2, 0], [2, 1, 0]]], dtype),
                fraction=[0.25, 0.75])
    out = run(**data)
    check(out.segment_force, [[[4, 12, 0], [12, 4, 0]]])
    check(out.node_force, [[[5, 9, 0], [2, 6, 0], [9, 1, 0]]])
    check(out.body_force, [[[14, 10, 0]]])
    check(out.body_torque, [[[0, 0, -30]]])
    check(out.velocity[0, 1], [0.125, 0.375, 0])
    np.testing.assert_array_equal(out.particle_force.sum(1) + out.node_force.sum(1), 0)
    moment = np.cross(data['pos'], out.particle_force).sum(1) + np.cross([2, 0, 0], out.node_force[:, 1])
    moment += (np.cross(data['xpos'], out.body_force) + out.body_torque).sum(1)
    np.testing.assert_array_equal(moment, 0)


@pytest.mark.parametrize('opposed', [True, False])
def test_symmetric_flow(dtype, opposed):
    data = scene(dtype)
    data.update(pos=np.array([[[0.5, 0, -0.5], [0.5, 0, 0.5]]], dtype),
                vel=np.array([[[1, 2, 0], [-1, -2, 0] if opposed else [1, 2, 0]]], dtype))
    out = run(**data)
    load = np.array([0, 0, 0] if opposed else [4, 12, 0])
    check(out.segment_force[0, 0], load)
    check(out.particle_force[0], [-load/2, -load/2])
    np.testing.assert_array_equal(np.cross(data['pos'], out.particle_force).sum(1)
                                  + np.cross([[0, 0, 0], [2, 0, 0]], out.node_force).sum(1), 0)


def test_kernel_and_volume(dtype):
    data = scene(dtype)
    data.update(pos=np.array([[[0.5, 0, 0], [0.5, 0.5, 0]]], dtype), mass=[1, 4], density=[1, 2],
                vel=np.array([[[1, 0, 0], [0, 1, 0]]], dtype))
    out = run(**data)
    load = np.array([128, 162, 0])/59
    check(out.fluid_vel[0, 0], [32/59, 27/59, 0])
    check(out.particle_force[0], [-32*load/59, -27*load/59])
    check(out.drag_force[0], [0.75*load, 0.25*load])


@pytest.mark.parametrize('case', ['outside', 'invalid', 'density', 'mass', 'edge', 'node', 'collapsed'])
def test_empty_exchange(dtype, case):
    data = scene(dtype)
    if case == 'outside':
        data['pos'] += 3
    elif case == 'invalid':
        data['valid'] = False
    elif case == 'density':
        data['density'][:] = np.nan
    elif case == 'mass':
        data['mass'][:] = 0
    elif case == 'edge':
        data['edge_valid'] = False
    elif case == 'node':
        data['node_valid'] = [True, False]
        data['position'][0, 1] = np.nan
    else:
        data['position'][0, 1] = 0
    out = run(**data)
    for field in (out.segment_force, out.drag_force, out.particle_force, out.fluid_vel):
        np.testing.assert_array_equal(field, 0)
    np.testing.assert_array_equal(out.vel, data['vel'])
    drift = case in ('outside', 'edge', 'node', 'collapsed')
    np.testing.assert_array_equal(out.pos, data['pos'] + (data['vel']/8 if drift else 0))
    tension = 0 if case in ('edge', 'node', 'collapsed') else 2
    np.testing.assert_array_equal(out.body_force[0, 0], [tension, 0, 0])
    if case == 'node':
        np.testing.assert_array_equal(out.position[0, 1], data['position'][0, 1])


def test_moving_support(dtype):
    data = scene(dtype)
    data['body_velocity'][0, 0] = [1, 2, 0]
    data['omega'][0, 0] = [0, 0, 2]
    data.update(body_fixed=True, fixed=[False, True])
    out = run(**data)
    check(out.sample_vel, [[[-0.75, 1.5, 0]]])
    check(out.tension, [[2.5]])
    check(out.segment_force, [[[7, 3, 0]]])
    check(out.reaction, [[[-7.75, -2.25, 0], [0.75, -0.75, 0]]])
    np.testing.assert_array_equal(out.position, [[[0, 0, 0], [2, 0, 0]]])
    np.testing.assert_array_equal(out.velocity, [[[-1, 2, 0], [0, 0, 0]]])
    for key in ('xpos', 'xquat', 'omega', 'velocity'):
        np.testing.assert_array_equal(getattr(out.body, key), data['body_velocity' if key == 'velocity' else key])


def rotate(quat, vector):
    result = np.empty(3)
    mujoco.mju_rotVecQuat(result, np.asarray(vector, float), quat)
    return result


def replay(data, out):
    def vector(key, node=0):
        return data[key][0, node].astype(float)

    step = float(data['dt'][0])
    quat, center, linear, spin = (vector(key) for key in ('xquat', 'xpos', 'body_velocity', 'omega'))
    arm = rotate(quat, data['anchor'])
    start, speed = center + arm, linear + np.cross(spin, arm)
    end, other = vector('position', 1), vector('velocity', 1)
    length = np.linalg.norm(end - start)
    direction = (end - start) / length
    point, sample = (3*start + end)/4, (3*speed + other)/4
    assert np.linalg.norm(point - vector('pos')) < 1
    slip = vector('vel') - sample
    drag = length * (3*slip - (direction @ slip)*direction)
    tension = 2*(length - 1) + 0.5*((other - speed) @ direction)
    load = 0.75*drag + tension*direction
    free = 0.25*drag - tension*direction
    torque = np.cross(arm, load)
    check(out.sample_pos[0, 0], point)
    check(out.sample_vel[0, 0], sample)
    check(out.tangent[0, 0], direction)
    check(out.segment_force[0, 0], drag)
    check(out.particle_force[0, 0], -drag)
    check(out.tension[0], [tension])
    check(out.node_force[0], [load, free])
    check(out.reaction[0], [-load, np.zeros(3)])
    check(out.body_force[0, 0], load)
    check(out.body_torque[0, 0], torque)
    fluid = vector('vel') - step*drag/2
    other += step*free/2
    linear += step*load/4
    center += step*linear
    inverse = quat * [1, -1, -1, -1]
    local = rotate(inverse, spin)
    inertia = data['inertia'].astype(float)
    rhs = rotate(inverse, torque) - np.cross(local, inertia @ local)
    spin += step*rotate(quat, np.linalg.solve(inertia, rhs))
    mujoco.mju_quatIntegrate(quat, rotate(inverse, spin), step)
    arm = rotate(quat, data['anchor'])
    check(out.vel[0, 0], fluid)
    check(out.pos[0, 0], vector('pos') + step*fluid)
    check(out.position[0], [center + arm, end + step*other])
    check(out.velocity[0], [linear + np.cross(spin, arm), other])
    check(out.body.xpos[0, 0], center)
    check(out.body.velocity[0, 0], linear)
    check(out.body.omega[0, 0], spin)
    check(out.body.xquat[0, 0], quat)


def test_two_steps(dtype):
    data = scene(dtype)
    data['dt'][:] = 1/32
    data['body_velocity'][0, 0] = [0.25, -0.25, 0.125]
    data['omega'][0, 0] = [0.25, -0.5, 0.125]
    data['velocity'][0, 1] = [0.125, -0.25, 0.5]
    for _ in range(2):
        out = run(**data)
        replay(data, out)
        data.update(pos=out.pos, vel=out.vel, position=out.position, velocity=out.velocity,
                    xpos=out.body.xpos, xquat=out.body.xquat, body_velocity=out.body.velocity, omega=out.body.omega)


def test_environment_isolation(dtype):
    data = scene(dtype, 129)
    index = np.arange(129)
    flow = index.astype(dtype)/128
    data['vel'][:, 0, 0] = flow
    data['dt'][:] = (1 + index % 4)/128
    data['edge_valid'] = (index % 3 != 1)[:, None]
    data['body_fixed'] = (index % 5 == 0)[:, None]
    out = run(**data)
    enabled = data['edge_valid'][:, 0]
    np.testing.assert_array_equal(out.body_force[:, 0, 0], enabled*(3*flow + 2))
    np.testing.assert_array_equal(out.body_torque[:, 0, 2], -enabled.astype(dtype)*(3*flow + 2))
    np.testing.assert_array_equal(out.vel[:, 0, 0], flow - data['dt']*enabled*2*flow)
    np.testing.assert_array_equal(out.velocity[:, 1, 0], data['dt']*enabled*(flow - 2)/2)
    np.testing.assert_array_equal(out.body.velocity[:, 0, 0],
                                  data['dt']*enabled*(3*flow + 2)*(index % 5 != 0)/4)
    data['vel'][128] *= -1
    changed = run(**data)
    for initial, updated in zip((*out[:-1], *out.body), (*changed[:-1], *changed.body), strict=True):
        np.testing.assert_array_equal(initial[:128], updated[:128])
    for initial, updated in ((out.vel, changed.vel), (out.position, changed.position),
                             (out.body.omega, changed.body.omega)):
        assert np.any(initial[128] != updated[128])


@pytest.mark.parametrize('fraction', [0, 1])
def test_two_bodies(dtype, fraction):
    data = scene(dtype)
    for name in ('xpos', 'xquat', 'body_velocity', 'omega'):
        data[name] = data[name].repeat(2, axis=1)
    data['xpos'][0, 0, 0] = 2
    data['pos'][0, 0, 0] = 2*fraction
    data.update(body_id=[1, 0], fraction=fraction, body_mass=np.array([0, 4], dtype))
    out = run(**data)
    load = np.array([4, 12, 0])
    left = (1-fraction)*load + [2, 0, 0]
    right = fraction*load - [2, 0, 0]
    check(out.body_force[0], [right, left])
    check(out.reaction[0], [-left, -right])
    check(out.body_torque[0], [[0, 0, -right[0]], [0, 0, -left[0]]])
    check(out.body.velocity[0, 1], left/32)
    np.testing.assert_array_equal(out.body.xpos[0, 0], data['xpos'][0, 0])
    np.testing.assert_array_equal(out.body.xquat[0, 0], data['xquat'][0, 0])
    np.testing.assert_array_equal(out.position[0, 1], [2, 0, 0])
