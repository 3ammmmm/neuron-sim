"""Both device paths consume the same changing snapshots.

Closed-form centroid samples and independent per-edge balance sheets.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.coupling.deformable.sph_fem_permeation.static import BINDING
from neuron_sim.coupling.deformable.sph_fem_permeation.reference import sph_fem_permeation as reference
from neuron_sim.coupling.deformable.sph_fem_permeation import static as schema
from neuron_sim.coupling.deformable.sph_fem_permeation import reference as numpy_ref
from tests.support import compiled as compile_support

CASES = ('shared', 'reverse', 'dry', 'empty', 'sealed', 'paused', 'balanced', 'outside', 'collapsed',
         'disabled', 'invalid', 'deformed', 'comoving', 'fixed', 'one_source', 'one_face', 'unequal',
         'recoil', 'moving_wall', 'boundary')


def _scene(count):
    def batch(value, dtype=np.float32):
        return np.repeat(np.array([value], dtype), count, axis=0)

    return dict(pos=batch([[1, 1, 0], [1, 1, 0]]), vel=batch([[4, -1, 5], [-2, 3, 1]]),
                mass=batch([1, 8]), valid=batch([1, 1], bool), pressure=batch([6, 10]),
                position=batch([[0, 0, 0], [3, 0, 0], [0, 3, 0], [3, 3, 0]]),
                velocity=batch([[3, 0, 0], [0, 3, 0], [0, 0, 3], [-3, 0, 3]]),
                fixed=batch([0, 1, 0, 1], bool), face_valid=batch([1, 1], bool),
                solid_pressure=batch([7, 5]), inventory=batch([2, 3]), permeability=batch([1, 1]),
                smoothing_length=batch(3), dt=batch(0.5), faces=np.array([[0, 1, 2], [1, 3, 2]]))


def _cases():
    data = _scene(len(CASES))
    row = CASES.index
    data['solid_pressure'][row('reverse'), 1] = 12
    data['solid_pressure'][row('dry')] = 12
    data['inventory'][row('dry')] = 0
    data['mass'][row('empty')] = 0
    data['permeability'][row('sealed')] = 0
    data['dt'][row('paused')] = 0
    data['solid_pressure'][row('balanced')] = 8
    data['pos'][row('outside'), :, 2] = 5
    data['position'][row('collapsed'), :, 1] = 0
    data['face_valid'][row('disabled'), 1] = False
    for name in ('position', 'velocity', 'solid_pressure', 'permeability', 'inventory'):
        data[name][row('disabled'), -1] = np.nan
    data['valid'][row('invalid')] = False
    for name in ('pos', 'vel', 'mass', 'pressure'):
        data[name][row('invalid')] = np.nan
    data['position'][row('deformed'), 2] = [0, 2, 1]
    data['vel'][row('comoving')] = data['velocity'][row('comoving')] = [2, -1, 4]
    data['fixed'][row('fixed')] = True
    data['valid'][row('one_source'), 1] = False
    data['face_valid'][row('one_face'), 0] = False
    data['pos'][row('unequal'), 1] = [1.75, 1.5, -0.25]
    data['mass'][row('recoil')] = 0
    data['solid_pressure'][row('recoil')] = 8.5
    data['velocity'][row('moving_wall'), 1] = [-4, 2, 1]
    data['pos'][row('boundary'), :, 2] = 3
    return data


def _launch(level, kernel, fields, folder):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.coupling.deformable.sph_fem_permeation import kernel as device

    assert device.BINDING is BINDING and kernel.writes == BINDING.writes
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    batches = []
    for index, inputs in enumerate(kernel.batches(fields)):
        if level == 'nki':
            outputs = kernel.simulate_batch(*inputs)
        else:
            compiler = compile_support.fresh()
            art = folder / str(index)
            art.mkdir(parents=True)
            neff, outputs = compiler.compile_trn2(kernel.function, *inputs, artifacts_dir=str(art),
                                                  simulate_compiled=True)
            size = Path(neff).stat().st_size
            assert size > 0
        assert outputs[0].dtype == np.int32 and np.isin(outputs[0], [0, 1]).all()
        batches.append(outputs)
    assert len(batches) == (fields.nenv + 128 * kernel.G - 1) // (128 * kernel.G)
    return device.unpack(kernel, fields, batches)


def _check(actual, expected, fixed):
    assert tuple(actual) == tuple(expected) == BINDING.writes
    worst = (0., '', 0)
    for name, target in expected.items():
        value = actual[name]
        assert value.shape == target.shape and value.dtype == target.dtype
        if target.dtype == bool:
            np.testing.assert_array_equal(value, target)
            continue
        finite = np.isfinite(target)
        np.testing.assert_array_equal(value[~finite], target[~finite], err_msg=name)
        ref = target.astype(np.float64)
        bound = 16 * np.finfo(np.float32).eps * (np.abs(ref[finite]) + 1)
        ratio = np.abs(value[finite].astype(np.float64) - ref[finite]) / bound
        peak = ratio.max(initial=0.)
        assert peak <= 1, (name, peak, value, target)
        if peak > worst[0]:
            worst = (float(peak), name, int(np.nonzero(finite)[0][ratio.argmax()]))
        if name in ('transfer', 'actual_mass', 'flux', 'requested_mass'):
            np.testing.assert_array_equal(np.sign(value), np.sign(target), err_msg=name)
    idle_particles = (expected['transfer'] == 0).all(axis=1)
    idle_faces = (expected['transfer'] == 0).all(axis=2)
    for name, mask in (('mass', idle_particles), ('inventory', idle_faces)):
        assert actual[name][mask].tobytes() == expected[name][mask].tobytes()
        assert np.all(actual[name][np.isfinite(actual[name])] >= 0)
    np.testing.assert_array_equal(actual['particle_impulse'][idle_particles], 0)
    for name in ('inventory_impulse', 'face_force'):
        np.testing.assert_array_equal(actual[name][idle_faces], 0)
    for name in ('node_force', 'reaction'):
        np.testing.assert_array_equal(actual[name][idle_faces.all(axis=1)], 0)
    np.testing.assert_array_equal(actual['reaction'][fixed], -actual['node_force'][fixed])
    np.testing.assert_array_equal(actual['reaction'][~fixed], 0)


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def level(request):
    return request.param


@pytest.fixture(scope='module')
def mixed(level, tmp_path_factory):
    from neuron_sim.coupling.deformable.sph_fem_permeation import kernel as device

    data = _cases()
    kernel, fields = device.prepare(**data)
    result = _launch(level, kernel, fields, tmp_path_factory.mktemp('permeation'))
    return result, reference(**data), fields.fixed


@pytest.mark.parametrize('case', CASES)
def test_exchange(mixed, case):
    result, reference_result, fixed = mixed
    index = CASES.index(case)
    actual, expected = [{key: value[[index]] for key, value in state.items()} for state in (result, reference_result)]
    _check(actual, expected, fixed[[index]])
    if case == 'shared':
        np.testing.assert_array_equal(actual['transfer'], [[[0.25, 1.125], [0.75, 3.375]]])
        wrong = actual['transfer'].copy()
        wrong[0, :, 0] = 1
        with pytest.raises(AssertionError):
            _check(dict(actual, transfer=wrong), expected, fixed[[index]])
    elif case == 'reverse':
        np.testing.assert_array_equal(actual['mass'], [[1.5, 8.375]])
        np.testing.assert_array_equal(actual['inventory'], [[4.125, 0]])
    elif case == 'comoving':
        np.testing.assert_array_equal(actual['face_force'], 0)


def test_reuse_and_recovery(level, tmp_path):
    from neuron_sim.coupling.deformable.sph_fem_permeation import kernel as device

    data = _scene(1)
    data['solid_pressure'][0, 1] = 12
    kernel, fields = device.prepare(**data)
    first = _launch(level, kernel, fields, tmp_path / 'first')
    _check(first, reference(**data), fields.fixed)
    data.update(mass=first['mass'], inventory=first['inventory'])
    data['position'][0, 3, 2] = 1
    data['velocity'][0, 0] = [2, 1, -1]
    data['pos'][0, 1] = [2, 1, 0]
    data['solid_pressure'][:] = [11, 2]
    data['permeability'][:] = [0.25, 0.5]
    second = _launch(level, kernel, SimpleNamespace(nenv=1, **data), tmp_path / 'second')
    _check(second, reference(**data), fields.fixed)
    assert second['actual_mass'][0, 0] < 0 < second['inventory'][0, 1]


@pytest.mark.parametrize('count', [7, 129])
def test_rigid_tail(level, count, tmp_path):
    from neuron_sim.coupling.deformable.sph_fem_permeation import kernel as device

    data = _scene(count)
    rng = np.random.default_rng(172 + count)
    rotation, _ = np.linalg.qr(rng.normal(size=(count, 3, 3)))
    rotation[:, :, 0] *= np.linalg.det(rotation)[:, None]
    shift = rng.uniform(-2, 2, (count, 1, 3))
    for name in ('pos', 'position', 'vel', 'velocity'):
        data[name][:] = data[name] @ rotation + (shift if name in ('pos', 'position') else 0)
    data['dt'][:] = rng.uniform(0.1, 0.8, count)
    data['smoothing_length'][:] = rng.uniform(2, 4, count)
    data['solid_pressure'][:] = [2, 14]
    data['permeability'][:] = rng.uniform(0.05, 0.6, (count, 2))
    data['face_valid'][1::3, 0] = False
    data['mass'][:, 0] = np.arange(count) / 32
    kernel, fields = device.prepare(**data, G=2 if count == 7 else 1)
    actual = _launch(level, kernel, fields, tmp_path)
    _check(actual, reference(**data), fields.fixed)
    assert actual['flux'][-1, 1] < 0


def test_single_particle(level, tmp_path):
    from neuron_sim.coupling.deformable.sph_fem_permeation import kernel as device

    data = _scene(1)
    for name in ('pos', 'vel', 'mass', 'valid', 'pressure'):
        data[name] = data[name][:, :1]
    data.update(faces=[[2, 1, 0]], face_valid=True, solid_pressure=2, permeability=0.5, inventory=0)
    kernel, fields = device.prepare(**data)
    actual = _launch(level, kernel, fields, tmp_path)
    _check(actual, reference(**data), fields.fixed)
    np.testing.assert_array_equal(actual['normal'], [[[0, 0, -1]]])
    np.testing.assert_array_equal(actual['transfer'], [[[1]]])


def test_shared_patch(level, tmp_path):
    from neuron_sim.coupling.deformable.sph_fem_permeation import kernel as device

    data = _scene(7)
    data.update(faces=[[0, 1, 2], [1, 3, 2], [0, 1, 3]], face_valid=True, solid_pressure=[1, 3, 12],
                inventory=[0, 0, 0.25], permeability=[0.25, 0.5, 1], smoothing_length=2.5, dt=0.25)
    data['pos'][:, 1] = [1.5, 1.75, 0.25]
    data['pos'][1::2, 1, 2] = 4
    data['mass'][:, 0] = np.arange(7) / 16
    kernel, fields = device.prepare(**data)
    actual = _launch(level, kernel, fields, tmp_path)
    expected = reference(**data)
    _check(actual, expected, fields.fixed)
    np.testing.assert_array_equal(actual['inventory'][:, 2], 0)
    outgoing = np.maximum(actual['transfer'], 0).astype(float).sum(axis=1)
    np.testing.assert_allclose(outgoing[:, 0], fields.mass[:, 0], atol=0, rtol=16 * np.finfo(np.float32).eps)
    impulses = np.concatenate((actual['particle_impulse'], actual['inventory_impulse'],
                               actual['node_force'] * fields.dt[:, None, None]), axis=1).astype(float)
    scale = (np.abs(expected['particle_impulse'].astype(float)).sum(axis=1)
             + np.abs(expected['inventory_impulse'].astype(float)).sum(axis=1)
             + np.abs(expected['node_force'].astype(float)).sum(axis=1) * fields.dt[:, None])
    assert np.all(np.abs(impulses.sum(axis=1)) <= 16 * np.finfo(np.float32).eps * (scale + 1))


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


@pytest.fixture(scope='module')
def check():
    maxima = {}

    def compare(actual, expected):
        reference = np.asarray(expected, np.float64)
        bound = 16 * np.finfo(actual.dtype).eps * (np.abs(reference) + 1)
        ratio = np.abs(actual.astype(np.float64) - reference) / bound
        peak = ratio.max(initial=0)
        maxima[actual.dtype.name] = max(maxima.get(actual.dtype.name, 0), peak)
        assert peak <= 1, (actual, expected, peak)

    yield compare


def scene(dtype, count=1):
    def batch(values):
        return np.repeat(np.array([values], dtype=dtype), count, axis=0)

    return dict(pos=batch([[1, 1, 0], [1, 1, 0]]), vel=batch([[4, -1, 5], [-2, 3, 1]]),
                mass=batch([1, 8]), valid=np.ones((count, 2), bool), pressure=batch([6, 10]),
                position=batch([[0, 0, 0], [3, 0, 0], [0, 3, 0], [3, 3, 0]]),
                velocity=batch([[3, 0, 0], [0, 3, 0], [0, 0, 3], [-3, 0, 3]]),
                fixed=np.array([False, True, False, True]), faces=np.array([[0, 1, 2], [1, 3, 2]]),
                face_valid=np.ones((count, 2), bool), solid_pressure=batch([7, 5]), inventory=batch([2, 3]),
                permeability=batch([1, 1]), smoothing_length=3, dt=dtype(0.5))


def run(data):
    result = numpy_ref.sph_fem_permeation(**data)
    assert tuple(result) == schema.BINDING.writes
    for name, value in result.items():
        assert value.dtype == (bool if name == 'active' else data['pos'].dtype)
        assert len(value) == len(data['pos'])
    return result


def test_binding(dtype):
    data = scene(dtype)
    assert schema.STAGES == ()
    assert schema.BINDING is numpy_ref.BINDING
    assert schema.BINDING.segment == 'sph_fem_permeation'
    assert tuple(key for key in data if key != 'faces') == schema.BINDING.reads
    run(data)


def test_single_deformed_triangle(dtype, check):
    data = scene(dtype)
    data['face_valid'][0, 1] = False
    data['valid'][0, 1] = False
    data['position'][0, 2] = [0, 4, 3]
    data['solid_pressure'][0, 0] = 5.75
    result = run(data)
    check(result['area'], [[7.5, 0]])
    check(result['normal'], [[[0, -0.6, 0.8], [0, 0, 0]]])
    check(result['wall_velocity'], [[[1, 1, 1], [0, 0, 0]]])
    check(result['requested_mass'], [[0.9375, 0]])
    check(result['flux'], [[1.875, 0]])
    check(result['mass'], [[0.0625, 8]])
    check(result['inventory'], [[2.9375, 3]])
    check(result['face_force'], [[[5.625, -3.75, 7.5], [0, 0, 0]]])
    np.testing.assert_array_equal(result['reaction'][0, 1], [-1.875, 1.25, -2.5])


def test_poly6_sampling(dtype, check):
    data = scene(dtype)
    data['smoothing_length'] = 2
    data['pos'][0, 1] = [2, 2, 0]
    data['solid_pressure'] = 6
    data['mass'] = 10
    result = run(data)
    check(result['fluid_pressure'], [[58 / 9, 86 / 9]])
    check(result['requested_mass'], [[1, 8]])
    check(result['transfer'], [[[8 / 9, 1 / 9], [8 / 9, 64 / 9]]])


def ledger(data, result, transfers, check):
    particle_mass = data['mass'].astype(float)
    inventory = data['inventory'].astype(float)
    particle = np.zeros_like(data['vel'], dtype=float)
    stored = np.zeros_like(result['inventory_impulse'], dtype=float)
    loads = np.zeros_like(stored)
    nodes = np.zeros_like(data['velocity'], dtype=float)
    for env, table in enumerate(transfers):
        for face, row in enumerate(table):
            corners = data['faces'][face]
            wall = sum(data['velocity'][env, node].astype(float) for node in corners) / 3
            for slot, amount in enumerate(row):
                carried = amount * data['vel'][env, slot].astype(float)
                particle_mass[env, slot] -= amount
                inventory[env, face] += amount
                particle[env, slot] -= carried
                stored[env, face] += amount * wall
                loads[env, face] += (carried - amount * wall) / float(data['dt'])
            for node in corners:
                nodes[env, node] += loads[env, face] / 3
    check(result['transfer'], transfers)
    check(result['actual_mass'], np.sum(transfers, axis=2))
    check(result['mass'], particle_mass)
    check(result['inventory'], inventory)
    check(result['particle_impulse'], particle)
    check(result['inventory_impulse'], stored)
    check(result['face_force'], loads)
    check(result['node_force'], nodes)
    check(result['reaction'], np.where(data['fixed'][:, None], -nodes, 0))
    assert (result['mass'] >= 0).all() and (result['inventory'] >= 0).all()


def test_competing_faces(dtype, check):
    data = scene(dtype)
    before = {key: np.copy(value) for key, value in data.items()}
    result = run(data)
    check(result['requested_mass'], [[2.25, 6.75]])
    ledger(data, result, [[[0.25, 1.125], [0.75, 3.375]]], check)
    for name, value in data.items():
        np.testing.assert_array_equal(value, before[name])


def test_reverse_no_recycling(dtype, check):
    data = scene(dtype)
    data['solid_pressure'][0, 1] = 12
    result = run(data)
    check(result['requested_mass'], [[2.25, -9]])
    ledger(data, result, [[[1, 1.125], [-1.5, -1.5]]], check)
    data.update(mass=result['mass'], inventory=result['inventory'])
    ledger(data, run(data), [[[1.125, 1.125], [0, 0]]], check)


def test_reverse_unsaturated(dtype, check):
    data = scene(dtype)
    data['solid_pressure'] = 8.5
    data['mass'][:] = 0
    ledger(data, run(data), [[[-0.5625, -0.5625], [-0.5625, -0.5625]]], check)


@pytest.mark.parametrize('mode', ['sealed', 'balanced', 'empty', 'outside', 'paused', 'invalid', 'collapsed'])
def test_no_response(dtype, mode):
    data = scene(dtype)
    if mode == 'sealed':
        data['permeability'] = 0
    elif mode == 'balanced':
        data['solid_pressure'] = 8
    elif mode == 'empty':
        data['mass'][:] = 0
    elif mode == 'outside':
        data['pos'][..., 2] = 3
    elif mode == 'paused':
        data['dt'] = 0
    elif mode == 'invalid':
        data['valid'][:] = False
        for key in ('pos', 'vel', 'mass', 'pressure'):
            data[key][:] = np.nan
    else:
        data['position'][..., 1] = 0
    result = run(data)
    np.testing.assert_array_equal(result['active'], mode != 'collapsed')
    for name in ('mass', 'inventory'):
        assert result[name].tobytes() == data[name].tobytes()
    for name in ('actual_mass', 'transfer', 'flux', 'particle_impulse', 'inventory_impulse',
                 'face_force', 'node_force', 'reaction'):
        np.testing.assert_array_equal(result[name], 0)


def test_rigid_motion(dtype, check):
    data = scene(dtype)
    rotation = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=dtype)
    for name in ('pos', 'position', 'vel', 'velocity'):
        data[name] = data[name] @ rotation.T + dtype(7 if name in ('pos', 'position') else -3)
    result = run(data)
    check(result['normal'], [[[1, 0, 0], [1, 0, 0]]])
    check(result['wall_velocity'], [[[-2, -2, -2], [-1, -4, -2]]])
    ledger(data, result, [[[0.25, 1.125], [0.75, 3.375]]], check)


def test_comoving_with_inactive_padding(dtype, check):
    data = scene(dtype, 7)
    data['vel'][:] = data['velocity'][:] = [2, -1, 4]
    data['face_valid'][:, 1] = False
    for key in ('position', 'velocity', 'solid_pressure', 'inventory', 'permeability'):
        data[key][:, -1] = np.nan
    data['mass'][:] = 8
    data['dt'] = np.arange(7, dtype=dtype) / 4
    data['smoothing_length'] = np.arange(1, 8, dtype=dtype)
    result = run(data)
    amount = 4.5 * np.arange(7) / 4
    check(result['actual_mass'][:, 0], amount)
    check(result['inventory_impulse'][:, 0], amount[:, None] * [2, -1, 4])
    check(result['mass'], np.repeat((8 - amount / 2)[:, None], 2, axis=1))
    np.testing.assert_array_equal(result['actual_mass'][:, 1], 0)
    assert np.isnan(result['inventory'][:, 1]).all()
    for key in ('face_force', 'node_force', 'reaction'):
        np.testing.assert_array_equal(result[key], 0)


def test_mixed_batch(dtype, check):
    data = scene(dtype, 129)
    index = np.arange(129)
    data['mass'][:, 0] = (index + 1) / 32
    data['face_valid'][::4, 0] = False
    data['position'][1::4, 3] = [1.5, 1.5, 0]
    data['solid_pressure'][2::4, 1] = 10
    data['permeability'][3::4] = 0
    tables = []
    for env in index:
        stock = (env + 1) / 32
        tables.append(([[0, 0], [min(stock, 3.375), 3.375]],
                       [[min(stock, 1.125), 1.125], [0, 0]],
                       [[min(stock, 1.125), 1.125], [-1.5, -1.5]],
                       [[0, 0], [0, 0]])[env % 4])
    result = run(data)
    np.testing.assert_array_equal(result['active'], np.column_stack((index % 4 != 0, index % 4 != 1)))
    ledger(data, result, tables, check)


@pytest.mark.parametrize('key', ['mass', 'inventory', 'permeability', 'dt', 'smoothing_length'])
def test_bad_parameter(dtype, key):
    data = scene(dtype)
    data[key] = -1
    with pytest.raises(ValueError):
        run(data)
