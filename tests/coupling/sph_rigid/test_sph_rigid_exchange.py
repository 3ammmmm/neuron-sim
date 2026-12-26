"""Independent Poly6 pair loads and one-step impulse budgets.

The kernel cases compare physical NKI and compiled trn2 batches to independent reference frames.
"""

import inspect
from contextlib import nullcontext
from itertools import count
from pathlib import Path

import mujoco
import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.coupling.sph_rigid.sph_rigid_exchange import static as contract
from neuron_sim.coupling.sph_rigid.sph_rigid_exchange import reference as exchange
from neuron_sim.coupling.sph_rigid.sph_rigid_exchange.static import BINDING, STATE
from neuron_sim.coupling.sph_rigid.sph_rigid_exchange.reference import run as kernel_reference
from tests.support.chip_probe import resources

dtypes = pytest.mark.parametrize('dtype', [np.float32, np.float64])


def scene(dtype, count=1):
    def batch(values, kind=dtype):
        return np.repeat(np.asarray(values, kind)[None], count, axis=0)

    data = dict(
        pos=batch([[1.25, .25, 0], [1, 0, .375], [-.75, 0, .25]]),
        vel=batch([[.25, 0, -.5], [0, -.125, 0], [.25, .25, 0]]),
        mass=batch([.5, 1, 2]), valid=batch([1, 1, 1], bool), fluid_density=batch([1.25, 1.5, 1.75]),
        boundary_local=batch([[.25, 0, 0], [0, .25, 0], [0, 0, .125], [0, 0, -.25]]),
        boundary_mass=batch([.25, .125, .375, .25]), boundary_valid=batch([1, 1, 1, 1], bool),
        wall_id=batch([2, 0, 1, 2], int), wall_body_id=batch([1, 0, 1], int),
        xpos=batch([[-1, 0, 0], [1, 0, 0]]), xquat=batch([[1, 0, 0, 0], [.5, .5, .5, .5]]),
        velocity=batch([[.125, 0, 0], [0, .25, -.125]]), omega=batch([[0, 1, 0], [.5, 0, 1]]),
        body_mass=batch([2, 4]), inertia=batch([2 * np.eye(3)] * 2),
        fixed=batch([0, 0], bool), kinematic=batch([0, 0], bool),
        pair=batch([[0, 0], [0, 1], [1, 1], [2, 2], [1, 3], [0, 2]], int),
        pair_valid=batch([1] * 6, bool), smoothing_length=1., reference_density=1., pressure_coefficient=.75,
        viscosity=.25, dt=np.linspace(.015625, .03125, count, dtype=dtype),
    )
    data['velocity'][:, 1, 0] = np.arange(count) / 256
    data['pair_valid'][1::3, 0] = False
    data['wall_body_id'][2::3, 0] = 0
    return data


def reference(data):
    fields = {name: value.astype(float) if isinstance(value, np.ndarray) and value.dtype.kind == 'f' else value
              for name, value in data.items()}
    expected = {name: fields[name].copy() for name in contract.STATE}
    for source, targets in [('boundary_local', ('boundary_pos', 'boundary_vel', 'reaction')),
                            ('mass', ('boundary_density',)), ('pos', ('pressure_force', 'viscosity_force')),
                            ('xpos', ('body_force', 'body_torque'))]:
        for name in targets:
            expected[name] = np.zeros_like(fields[source])
    mass = fields['mass']
    expected['bad_mass'] = fields['valid'] & (~np.isfinite(mass) | (mass <= 0))
    active = fields['valid'] & ~expected['bad_mass']
    radius = fields['smoothing_length']
    kernel = 315 / (64 * np.pi * radius**9)
    pairs = []
    for env in range(len(mass)):
        bodies = {}
        for sample in np.flatnonzero(fields['boundary_valid'][env]):
            point = env, sample
            body = env, fields['wall_body_id'][env, fields['wall_id'][point]]
            bodies[sample] = body
            offset = np.empty(3)
            mujoco.mju_rotVecQuat(offset, fields['boundary_local'][point], fields['xquat'][body])
            expected['boundary_pos'][point] = fields['xpos'][body] + offset
            expected['boundary_vel'][point] = fields['velocity'][body] + np.cross(fields['omega'][body], offset)
        for particle, sample in fields['pair'][env, fields['pair_valid'][env]]:
            fluid, point = (env, particle), (env, sample)
            if not active[fluid] or sample not in bodies:
                continue
            delta = fields['pos'][fluid] - expected['boundary_pos'][point]
            distance = np.linalg.norm(delta)
            if distance < radius:
                weight = fields['boundary_mass'][point]
                expected['boundary_density'][fluid] += weight * kernel * (radius**2 - distance**2)**3
                pairs.append((fluid, point, bodies[sample], delta, distance, weight))
    density = np.where(active, fields['fluid_density'], 0) + expected['boundary_density']
    expected['density'] = density
    pressure = fields['pressure_coefficient'] * (density - fields['reference_density'])
    expected['pressure'] = np.where(active, pressure, 0)
    for fluid, point, body, delta, distance, weight in pairs:
        scale = mass[fluid] * weight / density[fluid]**2
        normal = 12 * kernel * pressure[fluid] * scale * (radius**2 - distance**2)**2 * delta
        slip = expected['boundary_vel'][point] - fields['vel'][fluid]
        drag = 45 * fields['viscosity'] * scale * (radius - distance) / (np.pi * radius**6) * slip
        expected['pressure_force'][fluid] += normal
        expected['viscosity_force'][fluid] += drag
        expected['reaction'][point] -= normal + drag
        expected['body_force'][body] -= normal + drag
        arm = expected['boundary_pos'][point] - fields['xpos'][body]
        expected['body_torque'][body] -= np.cross(arm, normal + drag)
    expected['force'] = expected['pressure_force'] + expected['viscosity_force']
    for env, step in enumerate(fields['dt']):
        for particle in np.flatnonzero(active[env]):
            fluid = env, particle
            expected['vel'][fluid] += step * expected['force'][fluid] / mass[fluid]
            expected['pos'][fluid] += step * expected['vel'][fluid]
        for owner in range(fields['xpos'].shape[1]):
            body = env, owner
            if fields['fixed'][body] or fields['kinematic'][body] or not fields['body_mass'][body]:
                continue
            expected['velocity'][body] += step * expected['body_force'][body] / fields['body_mass'][body]
            expected['xpos'][body] += step * expected['velocity'][body]
            expected['omega'][body] += step * expected['body_torque'][body] / 2
            rotation = np.array([1., 0., 0., 0.])
            mujoco.mju_quatIntegrate(rotation, expected['omega'][body], step)
            mujoco.mju_mulQuat(expected['xquat'][body], rotation, fields['xquat'][body])
    return expected


def check(data):
    result = exchange.run(*(data[name] for name in contract.BINDING.reads))
    expected = reference(data)
    dtype = data['pos'].dtype
    maximum = 0.
    for name, actual in result._asdict().items():
        target = expected[name]
        assert actual.shape == target.shape
        if name == 'bad_mass':
            np.testing.assert_array_equal(actual, target, strict=True)
            continue
        assert actual.dtype == dtype
        ratio = abs(actual.astype(float) - target) / (16 * np.finfo(dtype).eps * (1 + abs(target)))
        assert np.all(ratio <= 1), (name, ratio.max())
        maximum = max(maximum, ratio.max(initial=0))
    return result


@dtypes
def test_binding_and_snapshot(dtype):
    assert exchange.BINDING is contract.BINDING
    assert contract.BINDING.segment == 'sph_rigid_exchange'
    assert tuple(inspect.signature(exchange.run).parameters) == contract.BINDING.reads
    data = scene(dtype)
    for value in data.values():
        if isinstance(value, np.ndarray):
            value.flags.writeable = False
    result = check(data)
    assert result._fields == contract.BINDING.writes
    assert set(result._fields) == set(reference(data))


@dtypes
@pytest.mark.parametrize('mode', ['fixed', 'kinematic', 'massless'])
def test_support(dtype, mode):
    data = scene(dtype)
    if mode == 'massless':
        data['body_mass'][:, 1] = 0
    else:
        data[mode][:, 1] = True
    if mode == 'fixed':
        data['velocity'][:, 1] = data['omega'][:, 1] = 0
    result = check(data)
    assert np.any(result.body_force[:, 1]) and np.any(result.body_torque[:, 1])
    for name in ('xpos', 'xquat', 'velocity', 'omega'):
        np.testing.assert_array_equal(getattr(result, name)[:, 1], data[name][:, 1], strict=True)


@dtypes
@pytest.mark.parametrize('count', [1, 7, 129])
def test_shared_walls_single_impulse(dtype, count):
    data = scene(dtype, count)
    result = check(data)
    fluid = data['mass'][..., None] * (result.vel.astype(float) - data['vel'])
    rigid = data['body_mass'][..., None] * (result.velocity.astype(float) - data['velocity'])
    spin = 2 * (result.omega.astype(float) - data['omega'])
    step = data['dt'][:, None, None]
    expected = reference(data)
    origin_moment = np.cross(expected['boundary_pos'], expected['reaction']).sum(axis=1)
    total = (spin + np.cross(data['xpos'], rigid)).sum(axis=1)
    for actual, target in [(fluid.sum(axis=1), -rigid.sum(axis=1)),
                           (rigid, step * expected['body_force']), (spin, step * expected['body_torque']),
                           (total, step[:, 0] * origin_moment)]:
        ratio = abs(actual - target) / (16 * np.finfo(dtype).eps * (1 + abs(target)))
        assert np.all(ratio <= 1)


@dtypes
def test_eccentric_pressure_only(dtype):
    data = scene(dtype)
    data['viscosity'] = 0.
    data['pair_valid'][:, 1:] = False
    result = check(data)
    load = result.force[0, 0, 0]
    assert load > 0
    np.testing.assert_array_equal(result.body_force[0, 1], [-load, 0, 0])
    np.testing.assert_array_equal(result.body_torque[0, 1], [0, 0, load / 4])


@dtypes
def test_refresh_after_motion_and_reassignment(dtype):
    data = scene(dtype)
    first = check(data)
    data.update({name: getattr(first, name) for name in contract.STATE})
    data['wall_body_id'][0, 2] = 0
    data['pair'][0, 0] = [2, 0]
    second = check(data)
    assert not np.array_equal(first.boundary_pos, second.boundary_pos)
    assert not np.array_equal(first.reaction, second.reaction)


@dtypes
def test_empty_after_contact(dtype):
    data = scene(dtype)
    assert np.any(check(data).force)
    data['pair'] = data['pair'][:, :0]
    data['pair_valid'] = data['pair_valid'][:, :0]
    result = check(data)
    for field in ('force', 'body_force', 'body_torque', 'reaction', 'boundary_density'):
        assert not np.any(getattr(result, field))


@dtypes
def test_disabled_padding_and_bad_mass(dtype):
    data = scene(dtype)
    data['mass'][0, 1] = np.nan
    data['boundary_valid'][0, 0] = False
    data['wall_id'][0, 0] = -99
    data['pair_valid'][0, -1] = False
    data['pair'][0, -1] = 999
    result = check(data)
    for name in ('pos', 'vel'):
        np.testing.assert_array_equal(getattr(result, name)[:, 1], data[name][:, 1], strict=True)
    for field in (result.boundary_pos, result.boundary_vel, result.reaction):
        assert not np.any(field[:, 0])


@dtypes
def test_reorder_all_local_slots_and_environments(dtype):
    data = scene(dtype, 129)
    order = np.random.default_rng(79).permutation(129)
    for name, value in data.items():
        if isinstance(value, np.ndarray):
            data[name] = value[order]
    for names, indices, size in [
        (('pos', 'vel', 'mass', 'valid', 'fluid_density'), data['pair'][..., 0], 3),
        (('boundary_local', 'boundary_mass', 'boundary_valid', 'wall_id'), data['pair'][..., 1], 4),
        (('wall_body_id',), data['wall_id'], 3),
        (('xpos', 'xquat', 'velocity', 'omega', 'body_mass', 'inertia', 'fixed', 'kinematic'), data['wall_body_id'], 2),
    ]:
        for name in names:
            data[name] = data[name][:, ::-1]
        indices[:] = size - 1 - indices
    data['pair'] = data['pair'][:, ::-1]
    data['pair_valid'] = data['pair_valid'][:, ::-1]
    check(data)


@dtypes
@pytest.mark.parametrize('field', ['wall_id', 'wall_body_id'])
def test_invalid_identity(dtype, field):
    data = scene(dtype)
    data[field][0, 0] = -1
    with pytest.raises(ValueError, match='out of range'):
        exchange.run(**data)


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def backend(request, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    if request.param == 'nki':
        return _testing.simulator_only, _conv.Kernel.simulate_batch
    from nki import _config

    from tests.support import compiled as compiled_support

    compile_trn2 = compiled_support.namespace()['compile_trn2']
    serial = count()

    def compiled(leaf, *inputs):
        folder = tmp_path / str(next(serial))
        folder.mkdir()
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            path, results = compile_trn2(leaf.function, *inputs, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(path).stat().st_size > 0
        log = (folder / 'log-neuron-cc.txt').read_text()
        assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
        report = resources(folder)
        assert report['instructions']['DMA'] == len(BINDING.reads) + len(BINDING.writes)
        assert 0 < report['sbuf_bytes_per_partition'] <= leaf.sbuf_peak
        for index, output in enumerate(results):
            assert_array_equal(output, np.load(folder / 'sg00' / f'output_{index}-birsim.npy'), strict=True)
        return results

    return nullcontext, compiled


def _check(actual, expected, data):
    assert tuple(actual) == BINDING.writes
    frozen = ~data['valid'] | expected.bad_mass
    prescribed = data['fixed'] | data['kinematic'] | (data['body_mass'] == 0)
    for name, target in expected._asdict().items():
        value = actual[name]
        assert value.shape == target.shape and value.dtype == target.dtype, name
        if name == 'bad_mass':
            assert_array_equal(value, target)
            continue
        finite = np.isfinite(target)
        assert_array_equal(value[~finite], target[~finite])
        error = np.zeros(target.shape, float)
        error[finite] = abs(value[finite].astype(float) - target[finite])
        ratio = error / (16 * float(np.finfo(np.float32).eps) * (1 + abs(target.astype(float))))
        env = np.unravel_index(np.nanargmax(ratio), ratio.shape)[0]
        assert np.all(ratio[finite] <= 1), (name, env, np.nanmax(ratio))
        if name in STATE:
            mask = frozen if name in ('pos', 'vel') else prescribed
            assert_array_equal(value[mask].view(np.uint32), data[name][mask].view(np.uint32))
        else:
            assert_array_equal(value[target == 0], 0)


@pytest.mark.simulator
def test_nki_single_wall():
    from neuron_sim.coupling.sph_rigid.sph_rigid_exchange import kernel
    from tests.support import kernel_contract_checks as _testing

    data = scene(np.float32, 7)
    data['wall_id'][:] = 0
    data['wall_body_id'] = data['wall_body_id'][:, :1]
    data['wall_body_id'][1::2] = 0
    data['pair'] = data['pair'][:, :3]
    data['pair_valid'] = data['pair_valid'][:, :3]
    expected = kernel_reference(**data)
    with _testing.simulator_only():
        result = kernel.run(*(data[name] for name in BINDING.reads))
    _check(result._asdict(), expected, data)
    data['wall_id'][0, 0] = 1
    with pytest.raises(ValueError, match='wall_id out of range'):
        kernel.bind(**data)
    data['wall_id'][0, 0] = 0
    data['wall_body_id'][0, 0] = -1
    with pytest.raises(ValueError, match='body_id out of range'):
        kernel.bind(**data)


@pytest.mark.simulator
@pytest.mark.parametrize('case', ['eccentric', 'shared', 'repeat', 'empty', 'outside', 'disabled',
                                  'fixed', 'kinematic', 'massless', 'bad_mass', 'inactive', 'drag',
                                  'stationary', 'reassign', 'withdraw', 'wide'])
def test_exchange(backend, case):
    from neuron_sim.coupling.sph_rigid.sph_rigid_exchange import kernel
    from neuron_sim.runtime import conv as _conv

    guard, launch = backend
    size = {'eccentric': 1, 'shared': 129, 'reassign': 129, 'wide': 2049}.get(case, 7)
    data = scene(np.float32, size)
    if case == 'eccentric':
        data['viscosity'] = 0.
        data['pair_valid'][:, 1:] = False
    elif case == 'repeat':
        data['pair'][:] = [0, 0]
    elif case == 'empty':
        for name in ('pair', 'pair_valid'):
            data[name] = data[name][:, :0]
    elif case == 'outside':
        data['pos'][:, :, 2] += 3
    elif case == 'disabled':
        data['boundary_valid'][:, :2] = False
        data['wall_id'][:, :2] = [-99, 999]
        data['wall_body_id'][:, 0] = -42
        data['pair_valid'][:, -1] = False
        data['pair'][:, -1] = [-1, 999]
    elif case in ('fixed', 'kinematic'):
        data[case][:, 1] = True
    elif case == 'massless':
        data['body_mass'][:, 1] = 0
    elif case == 'bad_mass':
        data['mass'][::2, :2] = [0, np.nan]
        data['mass'][1::2, :2] = [np.inf, -1]
    elif case == 'inactive':
        data['valid'][::2, 0] = False
        data['boundary_valid'][1::2, 2] = False
    elif case == 'drag':
        data['pressure_coefficient'] = 0.
    elif case == 'stationary':
        data['velocity'][:] = data['omega'][:] = 0
        data['fixed'][:] = True
    expected_data = data.copy()
    assert kernel.BINDING is BINDING
    for frame in range(2 if case in ('reassign', 'withdraw') else 1):
        if frame and case == 'reassign':
            data['wall_body_id'][::2, 2] = 0
            data['wall_id'][1::2, 0] = 1
            data['boundary_local'][:, 0] = [.125, -.25, .125]
            data['pair'][:, 0] = [2, 0]
            data['pair_valid'][:, 0] = True
            data['boundary_valid'][::3, 1] = False
        elif frame:
            data['pair_valid'][:] = False
        expected = kernel_reference(**expected_data)
        with guard():
            bound = kernel.bind(**data)
            if not frame:
                leaf = kernel.build(3, 4, 3, 2, max(1, data['pair'].shape[1]), G=16 if case == 'wide' else 1)
                assert (leaf.segment, leaf.reads, leaf.writes) == (BINDING.segment, BINDING.reads, BINDING.writes)
                assert 0 < leaf.sbuf_peak <= _conv.CAPACITY
            actual = kernel.execute(leaf, bound, launch)
        _check(actual, expected, data)
        if case == 'eccentric':
            load = actual['force'][0, 0, 0]
            assert load > 0
            assert_array_equal(actual['reaction'][0, 0], [-load, 0, 0])
            assert_array_equal(actual['body_torque'][0, 1], [0, 0, load / 4])
        if case == 'reassign' and frame:
            assert np.any(actual['reaction'][:, 0])
        if case == 'withdraw':
            assert bool(np.any(actual['force'])) == (frame == 0)
        for name in STATE:
            data[name] = actual[name]
            expected_data[name] = getattr(expected, name)
