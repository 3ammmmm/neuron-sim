"""Run identical control volumes through both real NKI paths.

Closed-form screen cases and an independent, scalar control-volume check.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.coupling.deformable.sph_porous_cloth.reference import sph_porous_cloth as reference
from neuron_sim.coupling.deformable.sph_porous_cloth.reference import sph_porous_cloth
from tests.support import compiled as compile_support


def _screen(case):
    nodes = np.array([[[-1, -1, 0], [1, -1, 0], [0, 2, 0]]], np.float32)
    data = dict(pos=np.array([[[0, 0, -0.5], [0, 0, 0.5]]], np.float32),
                vel=np.array([[[2, 0, 0], [0, -1, 0]]], np.float32), mass=[3, 6], density=2,
                pressure=[4, 2], valid=True, node_pos=nodes, node_vel=np.zeros_like(nodes),
                triangles=[[0, 1, 2]], smoothing_length=1, porosity=0.5, impedance=2,
                dt=0.25, fixed=[True, False, False])
    if case == 'closed':
        data['porosity'] = 0
    elif case == 'open':
        data['porosity'] = 1
    elif case == 'moving':
        data['pressure'] = 1
        data['node_vel'][0, 2, 2] = 3
    elif case == 'swapped':
        data['pos'] *= -1
    elif case == 'empty':
        data['pos'][0, 1, 2] = 0
    elif case == 'shared':
        data.update(triangles=[[0, 1, 2], [2, 1, 0]], porosity=[1, 0.5], dt=1)
    return data


def _mixed(count, seed):
    rng = np.random.default_rng(seed)

    def noise(*shape):
        return rng.uniform(-1, 1, (count, *shape)).astype(np.float32)

    index = np.arange(count)
    nodes = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0.1]], np.float32) + 0.06 * noise(4, 3)
    pos = np.array([[0.2, 0.3, -0.4], [0.6, 0.6, -0.3], [0.3, 0.4, 0.4], [0.7, 0.8, 0.5]], np.float32)
    pos = pos + 0.1 * noise(4, 3)
    pos[1::3, :, 2] *= -1
    pos[2::7, :, 2] = 0.5
    nodes[3::7, 3] = nodes[3::7, 1]
    active = np.ones((count, 2), bool)
    active[4::7, 1] = False
    nodes[4::7, 3] = np.nan
    opening = 0.55 + 0.3 * noise(2)
    opening[::7] = [0, 1]
    opening[~active] = np.nan
    resistance = 1.5 + 0.4 * noise(2)
    resistance[~active] = np.nan
    pressure = noise(4) + np.array([2, 2, -2, -2], np.float32)
    pressure[5::7, 0] = np.nan
    valid = np.ones((count, 4), bool)
    valid[6::7, 2] = False
    vel = noise(4, 3)
    vel[~valid] = np.nan
    return dict(pos=pos, vel=vel, mass=0.6 + 0.25 * noise(4), density=1.5 + 0.4 * noise(4),
                pressure=pressure, valid=valid, node_pos=nodes, node_vel=0.3 * noise(4, 3),
                triangles=[[0, 1, 2], [1, 2, 3]], smoothing_length=1.5, porosity=opening,
                impedance=resistance, dt=np.where(index % 3, 0.1, 1.5).astype(np.float32),
                fixed=noise(4) > 0, active=active)


def _check(actual, expected):
    assert actual.keys() == expected.keys()
    worst = 0.
    for name, target in expected.items():
        value = actual[name]
        assert value.shape == target.shape and value.dtype == target.dtype, name
        if target.dtype == bool:
            np.testing.assert_array_equal(value, target, err_msg=name)
            continue
        finite = np.isfinite(target)
        np.testing.assert_array_equal(value[~finite], target[~finite], err_msg=name)
        ref = target[finite].astype(np.float64)
        bound = 16 * np.finfo(np.float32).eps * (1 + np.abs(ref))
        ratio = np.abs(value[finite].astype(np.float64) - ref) / bound
        assert ratio.max(initial=0) <= 1, (name, ratio.max(), ratio.argmax())
        worst = max(worst, ratio.max(initial=0))


def _balance(fields, result, expected):
    step = fields.dt.astype(np.float64)[:, None, None]
    impulse = result['side_impulse'].astype(np.float64)
    terms = np.concatenate((impulse, (result['face_force'] * step)[:, :, None]), axis=2)
    scale = np.abs(expected['side_impulse'].astype(np.float64)).sum(axis=2) + np.abs(expected['face_force'] * step)
    assert np.all(np.abs(terms.sum(axis=2)) <= 16 * np.finfo(np.float32).eps * (1 + scale))
    np.testing.assert_array_equal(result['reaction'][fields.fixed], -result['node_force'][fields.fixed])
    np.testing.assert_array_equal(result['reaction'][~fields.fixed], 0)
    live = np.isfinite(fields.vel).all(axis=-1)
    before = np.where(live[..., None], fields.vel, 0).astype(np.float64) * fields.mass[..., None]

    def terms_for(state):
        after = np.where(live[..., None], state['vel'], 0).astype(np.float64) * state['mass'][..., None]
        return np.concatenate((after, -before, step * state['node_force']), axis=1)

    bound = 16 * np.finfo(np.float32).eps * (1 + np.abs(terms_for(expected)).sum(axis=1))
    assert np.all(np.abs(terms_for(result).sum(axis=1)) <= bound)


def _compile(kernel, inputs, folder):
    compiler = compile_support.fresh()
    folder.mkdir()
    neff, outputs = compiler.compile_trn2(kernel.function, *inputs, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    stats = compiler.instruction_counts(folder)
    assert stats['COPY_PREDICATED'] > 0
    return outputs


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case', ['half', 'closed', 'open', 'moving', 'swapped', 'empty', 'shared', 7, 129, 17])
def test_exchange(case, level, tmp_path, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.coupling.deformable.sph_porous_cloth import kernel as sph_porous_cloth

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    data = _mixed(case, 1260 + case) if isinstance(case, int) else _screen(case)
    if case == 129:
        for field in data.values():
            if isinstance(field, np.ndarray):
                field[[-1, -2]] = field[[-2, -1]]
    kernel, fields = sph_porous_cloth.prepare(**data, G=2 if case == 17 else 1)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    batches = []
    for batch, inputs in enumerate(kernel.batches(fields)):
        if level == 'nki':
            outputs = kernel.simulate_batch(*inputs)
        else:
            outputs = _compile(kernel, inputs, tmp_path / str(batch))
        for name, array in zip(kernel.writes, outputs, strict=True):
            if name in ('valid', 'coupled', 'limited'):
                assert array.dtype == np.int32 and np.isin(array, [0, 1]).all()
        batches.append(outputs)
    width = 128 * kernel.G
    assert len(batches) == (fields.nenv + width - 1) // width
    actual = sph_porous_cloth.unpack(kernel, fields, batches)
    expected = reference(**data)
    if case == 129:
        assert expected['coupled'][-1].all() and np.any(expected['flux'][-1] != 0)
    _check(actual, expected)
    _balance(fields, actual, expected)
    inactive = ~expected['coupled']
    for key in ('flux', 'requested_flux', 'face_force', 'transfer', 'withdrawn', 'deposited', 'side_impulse'):
        np.testing.assert_array_equal(actual[key][inactive], 0)
    unchanged = ~expected['coupled'].any(axis=1)
    for key in ('mass', 'vel'):
        np.testing.assert_array_equal(actual[key][unchanged], getattr(fields, key)[unchanged])
    if case == 'half':
        np.testing.assert_array_equal(actual['flux'], 1.5)
        np.testing.assert_array_equal(actual['reaction'][0, 0], [0, 0, -1])
        for key in ('reaction', 'side_impulse'):
            wrong = np.zeros_like(actual[key]) if key == 'reaction' else actual[key][:, :, ::-1]
            with pytest.raises(AssertionError):
                _check({**actual, key: wrong}, expected)
    if case == 'shared':
        np.testing.assert_array_equal(actual['flux'], [[1, -0.5]])
        np.testing.assert_array_equal(actual['valid'], [[False, True]])


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


@pytest.fixture
def plane(dtype):
    nodes = np.array([[[-1, -1, 0], [1, -1, 0], [0, 2, 0]]], dtype)
    return dict(pos=np.array([[[0, 0, -0.5], [0, 0, 0.5]]], dtype),
                vel=np.array([[[2, 0, 0], [0, -1, 0]]], dtype), mass=np.array([[3, 6]], dtype),
                density=2, pressure=[4, 2], valid=True, node_pos=nodes, node_vel=np.zeros_like(nodes),
                triangles=np.array([[0, 1, 2]]), smoothing_length=1, porosity=0.5, impedance=2,
                dt=0.25, fixed=[True, False, False])


def _reference_check(actual, expected, scale=None):
    expected = np.asarray(expected, np.float64)
    bound = 16 * np.finfo(actual.dtype).eps * (1 + (np.abs(expected) if scale is None else scale))
    ratio = np.abs(actual.astype(np.float64) - expected) / bound
    assert ratio.max() <= 1, ratio.max()
    return ratio.max()


def _reference_balance(data, result):
    old = data['mass'].astype(float)[..., None] * data['vel']
    new = result['mass'].astype(float)[..., None] * result['vel']
    step = np.asarray(data['dt'], float).reshape(-1, 1, 1)
    free = (result['node_force'] + result['reaction']).astype(float) * step
    external = result['reaction'].astype(float) * step
    terms = np.concatenate((new, -old, free, -external), axis=1)
    bound = 16 * np.finfo(data['pos'].dtype).eps * (1 + np.abs(terms).sum(axis=1))
    assert np.all(np.abs(terms.sum(axis=1)) <= bound)
    np.testing.assert_array_equal(result['reaction'], np.where(
        np.asarray(data['fixed'])[..., None], -result['node_force'], 0))
    _reference_check(result['mass'].sum(axis=1), data['mass'].astype(float).sum(axis=1))


@pytest.mark.parametrize('opening', [0, 0.5, 1])
def test_screen(plane, opening):
    plane['porosity'] = opening
    result = sph_porous_cloth(**plane)
    np.testing.assert_array_equal(result['flux'], 3 * opening)
    np.testing.assert_array_equal(result['limited'], False)
    np.testing.assert_array_equal(result['node_force'][0, :, 2], 2 * (1 - opening))
    np.testing.assert_array_equal(result['reaction'][0, 0], [0, 0, -2 * (1 - opening)])
    moved = 1.5 * opening
    np.testing.assert_array_equal(result['mass'], [[3 - moved, 6 + moved]])
    impulse = -0.75 * (1 - opening)
    carried = moved * np.array([2, 0, impulse / 3])
    np.testing.assert_array_equal(result['transfer'][0, 0], carried)
    _reference_check(result['side_impulse'][0, 0], np.array([0, 0, impulse]) + np.stack((-carried, carried)))
    _reference_balance(plane, result)


def test_reverse_pressure_and_winding(plane):
    plane['pressure'] = [-2, 2]
    result = sph_porous_cloth(**plane)
    np.testing.assert_array_equal(result['flux'], -3)
    np.testing.assert_array_equal(result['mass'], [[4.5, 4.5]])
    plane['triangles'] = plane['triangles'][:, ::-1]
    flipped = sph_porous_cloth(**plane)
    for key in ('flux', 'requested_flux', 'normal', 'pressure_jump'):
        np.testing.assert_array_equal(flipped[key], -result[key])
    for key in ('relative_velocity', 'side_pressure', 'side_impulse'):
        np.testing.assert_array_equal(flipped[key], result[key][:, :, ::-1])
    for key in ('withdrawn', 'deposited', 'mass', 'vel', 'node_force', 'reaction', 'transfer'):
        np.testing.assert_array_equal(flipped[key], result[key])
    _reference_balance(plane, flipped)


def test_moving_surface(plane):
    plane['pressure'] = 1
    plane['node_vel'][0, 2, 2] = 3
    result = sph_porous_cloth(**plane)
    np.testing.assert_array_equal(result['flux'], -1.5)
    np.testing.assert_array_equal(result['relative_velocity'][0, 0, :, 2], -1)
    plane['node_vel'] += [1, 2, -4]
    plane['vel'] += [1, 2, -4]
    moved = sph_porous_cloth(**plane)
    for key in ('flux', 'relative_velocity', 'node_force', 'mass'):
        np.testing.assert_array_equal(moved[key], result[key])
    _reference_check(moved['vel'], result['vel'].astype(float) + [1, 2, -4])
    _reference_balance(plane, moved)


@pytest.mark.parametrize('case', ['empty_minus', 'empty_plus', 'outside', 'disabled', 'collapsed', 'coplanar'])
def test_no_exchange(plane, case):
    if case.startswith('empty'):
        plane['valid'] = [case == 'empty_plus', case == 'empty_minus']
    elif case == 'outside':
        plane['pos'][0, 1, 2] = 1.25
    elif case == 'disabled':
        plane['active'] = False
    elif case == 'collapsed':
        plane['triangles'][0, 1] = 0
    else:
        plane['pos'][0, 1, 2] = 0
    with np.errstate(all='raise'):
        result = sph_porous_cloth(**plane)
    for key in ('coupled', 'limited', 'flux', 'requested_flux', 'side_impulse', 'node_force', 'reaction'):
        np.testing.assert_array_equal(result[key], 0)
    for key in ('mass', 'vel'):
        np.testing.assert_array_equal(result[key], plane[key])


def test_shared_supply(plane):
    plane.update(triangles=np.array([[0, 1, 2], [2, 1, 0]]), porosity=[1, 0.5], dt=1)
    result = sph_porous_cloth(**plane)
    np.testing.assert_array_equal(result['requested_flux'], [[3, -1.5]])
    np.testing.assert_array_equal(result['limited'], True)
    np.testing.assert_array_equal(result['flux'], [[1, -0.5]])
    np.testing.assert_array_equal(result['withdrawn'][0], [[2, 0], [1, 0]])
    np.testing.assert_array_equal(result['mass'], [[0, 9]])
    np.testing.assert_array_equal(result['valid'], [[False, True]])
    _reference_balance(plane, result)


def test_missing_reaction_detected(plane):
    result = sph_porous_cloth(**plane)
    _reference_balance(plane, result)
    result['node_force'][:] = 0
    result['reaction'][:] = 0
    with pytest.raises(AssertionError):
        _reference_balance(plane, result)


def test_rounded_support(plane):
    for key in ('pos', 'vel', 'node_pos', 'node_vel'):
        plane[key] = np.repeat(plane[key], 129, axis=0)
    plane['pos'][:, 1, 2] = np.linspace(0.5, 1.5, 129) - 2**-26
    radius = plane['pos'][:, 1, 2].astype(float)
    result = sph_porous_cloth(**plane)
    tied = np.zeros(len(radius), bool)
    if plane['pos'].dtype == np.float32:
        tied = np.abs(radius**2 - 1) < 16 * np.finfo(np.float32).eps * 2
        assert tied.mean() <= 0.01
    coupled = result['coupled'][:, 0]
    np.testing.assert_array_equal(coupled[~tied], radius[~tied] < 1)
    np.testing.assert_array_equal(result['flux'][:, 0], np.where(coupled, 1.5, 0))
    np.testing.assert_array_equal(result['mass'][:, 0], np.where(coupled, 2.25, 3))


def test_padding_and_equilibrium(plane, dtype):
    plane.update(pressure=[-2, -2, np.nan], valid=[True, True, False], mass=np.array([[3, 6, 8]], dtype))
    for key in ('pos', 'vel'):
        plane[key] = np.concatenate((plane[key], np.full((1, 1, 3), np.nan, dtype)), axis=1)
    with np.errstate(all='raise'):
        result = sph_porous_cloth(**plane)
    np.testing.assert_array_equal(result['valid'], [plane['valid']])
    np.testing.assert_array_equal(result['coupled'], True)
    np.testing.assert_array_equal(result['side_pressure'], -2)
    for key in ('flux', 'side_impulse', 'node_force', 'reaction'):
        np.testing.assert_array_equal(result[key], 0)
    for key in ('mass', 'vel'):
        np.testing.assert_array_equal(result[key], plane[key])


def _control(data):
    pos, vel, mass, density, pressure, nodes, speeds, opening, resistance = (
        data[key].astype(float) for key in ('pos', 'vel', 'mass', 'density', 'pressure', 'node_pos',
                                            'node_vel', 'porosity', 'impedance'))
    step = float(data['dt'])
    faces = data['triangles']
    force = np.zeros((len(faces), 3))
    loads = np.zeros_like(vel)
    requested = np.zeros(len(faces))
    out = np.zeros((len(faces), len(pos)))
    receive = np.zeros_like(out)
    pressures = np.zeros((len(faces), 2))
    relative = np.zeros((len(faces), 2, 3))
    for face, ids in enumerate(faces):
        vertices = nodes[ids]
        vector = sum(np.cross(nodes[left], nodes[right]) for left, right in zip(ids, np.roll(ids, -1), strict=True)) / 2
        area = np.linalg.norm(vector)
        center = sum(vertices) / 3
        shares = np.zeros((2, len(pos)))
        for particle, point in enumerate(pos):
            offset = point - center
            radius = np.linalg.norm(offset)
            side = int(offset @ vector > 0)
            if radius < data['smoothing_length'] and offset @ vector != 0:
                kernel = (data['smoothing_length']**2 - radius**2)**3
                shares[side, particle] = mass[particle] / density[particle] * kernel
        for side, weights in enumerate(shares):
            weights /= sum(weights)
            pressures[face, side] = weights @ pressure
            relative[face, side] = weights @ (vel - sum(speeds[ids]) / 3)
        sweep = sum(relative[face]) @ vector / 2
        potential = area * (pressures[face, 0] - pressures[face, 1]) / resistance[face] + sweep
        requested[face] = opening[face] * potential
        force[face] = (1 - opening[face]) * resistance[face] * potential * vector / area
        for weights in shares:
            loads -= np.outer(weights, force[face]) * step / 2
        source = int(potential < 0)
        out[face] = abs(requested[face]) * step * shares[source] * density
        receive[face] = shares[1 - source]

    limited = np.zeros(len(faces), bool)
    remaining = mass.copy()
    for particle, supply in enumerate(mass):
        demand = sum(out[:, particle])
        remaining[particle] = max(supply - demand, 0)
        if demand > supply:
            limited |= out[:, particle] > 0
            out[:, particle] *= supply / demand
    momentum = mass[:, None] * vel + loads
    deposited = np.zeros_like(out)
    transfer = np.zeros_like(force)
    impulse = np.zeros_like(relative)
    flux = np.zeros(len(faces))
    for face, amount in enumerate(out):
        source = int(requested[face] < 0)
        deposited[face] = sum(amount) * receive[face]
        flux[face] = (-1)**source * sum(amount / density) / step
        impulse[face] = -force[face] * step / 2
        for particle, debit in enumerate(amount):
            packet = debit * (vel[particle] + loads[particle] / mass[particle])
            transfer[face] += packet
            momentum[particle] -= packet
            momentum += np.outer(receive[face], packet)
            impulse[face, source] -= packet
            impulse[face, 1 - source] += packet
    final = remaining + sum(deposited)
    velocity = vel + loads / mass[:, None]
    velocity[final > 0] = momentum[final > 0] / final[final > 0, None]
    node_force = np.array([sum(force[index] / 3 for index, ids in enumerate(faces) if node in ids)
                           for node in range(len(nodes))])
    return dict(side_pressure=pressures, relative_velocity=relative, requested_flux=requested, flux=flux,
                limited=limited, withdrawn=out, deposited=deposited, transfer=transfer, side_impulse=impulse,
                face_force=force, node_force=node_force, mass=final, momentum=momentum, vel=velocity)


@pytest.mark.parametrize('count', [1, 7, 129])
def test_control_volumes(dtype, count):
    rng = np.random.default_rng(2601)

    def noise(*shape):
        return rng.uniform(-1, 1, (count, *shape))

    nodes = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0.1]]) + 0.09 * noise(4, 3)
    pos = np.array([[0.2, 0.3, -0.4], [0.6, 0.6, -0.3], [0.3, 0.4, 0.4], [0.7, 0.8, 0.5]]) + 0.1 * noise(4, 3)
    data = dict(pos=pos, vel=noise(4, 3), mass=0.6 + 0.25 * noise(4), density=1.5 + 0.4 * noise(4),
                pressure=noise(4) + np.where(np.arange(count)[:, None] % 2, -1, 1) * np.array([2, 2, -2, -2]),
                node_pos=nodes, node_vel=0.3 * noise(4, 3), porosity=0.6 + 0.3 * noise(2),
                impedance=1.5 + 0.4 * noise(2), dt=np.where(np.arange(count) % 3, 0.1, 1.5))
    data = {key: value.astype(dtype) for key, value in data.items()}
    shared = dict(triangles=np.array([[0, 1, 2], [1, 2, 3]]), smoothing_length=1.5, valid=True)
    data['fixed'] = noise(4) > 0
    result = sph_porous_cloth(**data, **shared)
    assert result['coupled'].all()
    assert all(value.dtype == (bool if key in ('coupled', 'limited', 'valid') else dtype)
               for key, value in result.items())
    _reference_balance(data, result)
    ratios = []
    for env in range(count):
        expected = _control({**shared, **{key: value[env] for key, value in data.items()}})
        np.testing.assert_array_equal(result['limited'][env], expected.pop('limited'))
        np.testing.assert_array_equal(result['valid'][env], expected['mass'] > 0)
        for key, ref in expected.items():
            actual = result['mass'][env, :, None] * result['vel'][env] if key == 'momentum' else result[key][env]
            ratios.append(_reference_check(actual, ref))
