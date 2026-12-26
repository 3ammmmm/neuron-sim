"""Exercise the same physical batches in NKI and trn2 compiler simulation."""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.coupling.deformable.fem_pbd_binding.reference import project as reference
from neuron_sim.fem.core.fem_embedded_surface.reference import fem_embedded_surface
from neuron_sim.coupling.deformable.fem_pbd_binding.reference import project
from tests.support import compiled as compile_support

TETS = np.array([[0, 1, 2, 3], [1, 2, 3, 4]], np.int32)
CASES = [
    ('shared', 129, 4), ('single_sweep', 7, 1), ('zero_sweeps', 1, 0), ('fem_fixed', 7, 4),
    ('pbd_fixed', 1, 4), ('both_fixed', 7, 4), ('unbound', 7, 4), ('disabled', 1, 4),
    ('zero_weight', 7, 4), ('rigid', 7, 4), ('mixed', 129, 4), ('retarget', 7, 4), ('empty', 1, 1),
    ('isolated_nan', 7, 4),
]


def _scene(case, count, iterations):
    rng = np.random.default_rng(117 + count)

    def state(nodes):
        return rng.integers(-64, 65, (count, nodes, 3)).astype(np.float32) / 64

    def repeat(values):
        return np.broadcast_to(np.array(values, np.float32), (count, *np.shape(values))).copy()

    data = dict(
        timestep=0.5, iterations=iterations, tets=TETS, tet_valid=np.ones((count, 2), bool),
        fem_position=state(5), fem_velocity=state(5), fem_inv_mass=repeat([1, 0, 2, 0.5, 1.5]),
        pbd_position=state(4), pbd_velocity=state(4), pbd_inv_mass=repeat([0.75, 1.25, 0, 2]),
        owner=np.array([0, 1, 0]), particles=np.array([[0, 1], [1, 2], [1, 3]]),
        fem_weights=np.array([[1, 2, 3, 2], [2, 1, 2, 3], [4, 1, 1, 2]], np.float32) / 8,
        pbd_weights=repeat([[0.75, 0.25], [0.5, 0.5], [0.25, 0.75]]),
        constraint_valid=np.ones((count, 3), bool), compliance=repeat([0, 0.125, 0.03125]),
    )
    if case in ('fem_fixed', 'pbd_fixed', 'both_fixed'):
        for side in ('fem', 'pbd'):
            if case.startswith((side, 'both')):
                data[side + '_inv_mass'].fill(0)
                data[side + '_velocity'][0, 0] = -0.
    elif case in ('unbound', 'isolated_nan'):
        data['owner'][:] = [-1, 2, 1]
        data['fem_weights'][:2] = np.nan
        data['tet_valid'][::2, 1] = False
        if case == 'isolated_nan':
            data['fem_position'][:, 4, 0] = np.nan
            data['pbd_position'][:, 0, 2] = np.nan
    elif case == 'disabled':
        data['constraint_valid'].fill(False)
        for name in ('compliance', 'fem_weights', 'pbd_weights'):
            data[name].fill(np.nan)
    elif case == 'zero_weight':
        data['fem_weights'][1] = [1, 0, 0, 0]
        data['pbd_weights'][:, 1] = [0, 1]
    elif case == 'rigid':
        data['compliance'].fill(0)
        data['timestep'] = 0.3
    elif case == 'mixed':
        data['tet_valid'][::3, 0] = False
        data['constraint_valid'][1::4, 1] = False
        data['fem_inv_mass'][::5] = 0
        data['pbd_inv_mass'][::7] = 0
        data['pbd_weights'][::2, 2] = [0.625, 0.375]
        data['pbd_weights'][~data['constraint_valid']] = np.nan
    elif case == 'retarget':
        data['tet_valid'][::2, 0] = False
        data['fem_inv_mass'][::3, 2] = 0
        data['pbd_inv_mass'][1::2, 3] = 0.25
        data['owner'][:] = [1, 0, 1]
        data['particles'][:] = [[1, 3], [0, 3], [2, 3]]
        data['fem_weights'][0] = [0.1, 0.2, 0.4, 0.3]
        data['pbd_weights'][:, 0] = [0.6, 0.4]
    elif case == 'empty':
        for name in ('particles', 'owner', 'fem_weights'):
            data[name] = data[name][:0]
        for name in ('pbd_weights', 'compliance', 'constraint_valid'):
            data[name] = data[name][:, :0]
    return data


def _check(actual, expected, data):
    assert actual._fields == expected._fields
    worst = (0., '', ())
    for name, got, ref in zip(expected._fields, actual, expected, strict=True):
        assert got.shape == ref.shape and got.dtype == ref.dtype
        if name == 'no_response':
            np.testing.assert_array_equal(got, ref)
            continue
        assert ref.dtype == np.float32
        for predicate in (np.isnan, np.isposinf, np.isneginf):
            np.testing.assert_array_equal(predicate(got), predicate(ref))
        if name.endswith(('_position', '_velocity', '_impulse')):
            fixed = data[name.split('_')[0] + '_inv_mass'] == 0
            exact = ~fixed if name.endswith('_impulse') else fixed
            exact |= expected.no_response.all(axis=1)[:, None]
        else:
            exact = expected.no_response
        np.testing.assert_array_equal(got[exact].view(np.uint32), ref[exact].view(np.uint32), err_msg=name)
        finite = np.isfinite(ref)
        ratio = np.zeros(ref.shape, np.float64)
        target = ref[finite].astype(np.float64)
        ratio[finite] = abs(got[finite] - target) / (16 * np.finfo(np.float32).eps * (1 + abs(target)))
        if ratio.max(initial=0) > worst[0]:
            worst = float(ratio.max()), name, tuple(map(int, np.unravel_index(ratio.argmax(), ratio.shape)))
    assert worst[0] <= 1, worst


@pytest.fixture(scope='module')
def kernels():
    return {}


@pytest.mark.parametrize('level', [pytest.param('level1', marks=pytest.mark.simulator),
                                   pytest.param('level2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,count,iterations', CASES)
def test_projection(level, case, count, iterations, kernels, tmp_path, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.coupling.deformable.fem_pbd_binding import kernel as binding

    data = _scene(case, count, iterations)
    key = len(data['owner']), iterations
    if key not in kernels:
        kernels[key] = binding.build(TETS, 5, 4, key[0], 2, iterations)
    kernel = kernels[key]
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    launches = 0
    if level == 'level2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
        compiler = compile_support.namespace()

    def launch(*args):
        nonlocal launches
        launches += 1
        if level == 'level1':
            output = kernel.simulate_batch(*args)
        else:
            folder = tmp_path / str(launches)
            folder.mkdir()
            neff, output = compiler['compile_trn2'](kernel.function, *args, artifacts_dir=str(folder),
                                                    simulate_compiled=True)
            counts = compiler['instruction_counts'](folder)
            assert Path(neff).stat().st_size > 0 and counts['TENSOR_TENSOR'] > 0
        assert output[-1].dtype == np.int32 and np.isin(output[-1], (0, 1)).all()
        return output

    def evaluate(inputs):
        expected = reference(**inputs)
        actual = binding.run(kernel, binding.pack(**inputs), launch)
        _check(actual, expected, inputs)
        return actual

    if case == 'retarget':
        before = evaluate(_scene('shared', count, iterations))
    actual = evaluate(data)
    if case == 'retarget':
        assert not np.array_equal(before.fem_anchor, actual.fem_anchor)
        assert not np.array_equal(before.pbd_position, actual.pbd_position)
    assert launches == (count + 127) // 128 + int(case == 'retarget')


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def scene(dtype, count=1):
    rng = np.random.default_rng(817)
    fem = rng.uniform(-1, 1, (count, 6, 3)).astype(dtype)
    pbd = rng.uniform(-1, 1, (count, 5, 3)).astype(dtype)
    return dict(
        timestep=0.5, iterations=4,
        fem_position=fem, fem_velocity=fem / 4, pbd_position=pbd, pbd_velocity=-pbd / 2,
        fem_inv_mass=np.tile(np.array([1, 0, 2, 0.5, 1.5, 2], dtype), (count, 1)),
        pbd_inv_mass=np.tile(np.array([0.5, 2, 0, 1, 1], dtype), (count, 1)),
        tets=np.array([[0, 1, 2, 3], [4, 2, 1, 3]]), tet_valid=np.ones((count, 2), bool),
        owner=np.array([0, 1, 0]), particles=np.array([[0, 1, 2], [3, 2, 1], [0, 2, 3]]),
        fem_weights=np.array([[1, 2, 3, 2], [2, 1, 4, 1], [3, 1, 2, 2]], dtype) / 8,
        pbd_weights=np.tile(np.array([[2, 1, 1], [1, 2, 1], [1, 1, 2]], dtype) / 4, (count, 1, 1)),
        compliance=np.tile(np.array([0, 0.125, 0.03125], dtype), (count, 1)),
        constraint_valid=np.ones((count, 3), bool),
    )


def check(actual, expected):
    assert actual.shape == expected.shape
    ratio = np.abs(actual.astype(float) - expected) / (16 * np.finfo(actual.dtype).eps * (1 + np.abs(expected)))
    peak = ratio.max(initial=0)
    assert peak <= 1


def dense(data, env):
    def join(field):
        return np.concatenate([data[side + '_' + field][env] for side in ('fem', 'pbd')]).astype(float)

    initial = join('position')
    mass = join('inv_mass')
    split = data['fem_position'].shape[1]
    matrix = np.zeros((len(data['owner']), len(initial)))
    for row, cell in enumerate(data['owner']):
        if (0 <= cell < len(data['tets']) and data['tet_valid'][env, cell]
                and data['constraint_valid'][env, row]):
            matrix[row, data['tets'][cell]] = data['fem_weights'][row]
            matrix[row, split + data['particles'][row]] = -data['pbd_weights'][env, row]
    gram = matrix @ np.diag(mass) @ matrix.T
    response = gram.diagonal()
    dt = data['timestep']
    system = gram + np.diag(data['compliance'][env].astype(float) / dt**2)
    rhs = -matrix @ initial
    dual = np.zeros_like(rhs)
    for _ in range(data['iterations']):
        for row in np.flatnonzero(response):
            dual[row] = 0
            dual[row] = (rhs[row] - system[row] @ dual) / system[row, row]
    load = matrix.T @ dual
    displacement = mass[:, None] * load
    final = initial + displacement
    return (final, join('velocity') + displacement / dt, np.where(mass[:, None] == 0, -load / dt, 0),
            matrix[:, :split] @ final[:split], -matrix[:, split:] @ final[split:], response, dual)


@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('iterations', [0, 1, 5])
def test_dense_shared(dtype, count, iterations):
    data = scene(dtype, count)
    data['iterations'] = iterations
    data['tet_valid'][1::4, 0] = False
    data['constraint_valid'][2::5, 2] = False
    data['pbd_weights'][1::2] = data['pbd_weights'][1::2, :, ::-1].copy()
    data['fem_inv_mass'][3::7] = 0
    data['pbd_inv_mass'][3::7] = 0
    for value in data.values():
        if isinstance(value, np.ndarray):
            value.flags.writeable = False
    result = project(**data)
    assert all(field.dtype == dtype for field in result[:-1])
    expected = tuple(map(np.stack, zip(*(dense(data, env) for env in range(count)), strict=True)))
    for index in range(3):
        check(np.concatenate(result[2 * index:2 * index + 2], axis=1), expected[index])
    for field, ref in zip(result[6:-1], expected[3:], strict=True):
        check(field, ref)
    np.testing.assert_array_equal(result.no_response, expected[-2] == 0, strict=True)
    assert not result.multiplier[result.no_response].any()
    for side in ('fem', 'pbd'):
        fixed = data[side + '_inv_mass'] == 0
        for field in ('position', 'velocity'):
            name = side + '_' + field
            assert getattr(result, name)[fixed].tobytes() == data[name][fixed].tobytes()
        assert not getattr(result, side + '_support_impulse')[~fixed].any()


@pytest.mark.parametrize('fixed', ['neither', 'fem', 'pbd', 'both'])
@pytest.mark.parametrize('compliance', [0, 0.0625])
def test_scalar_projection(dtype, fixed, compliance):
    data = scene(dtype)
    data['constraint_valid'][0, 1:] = False
    data['compliance'][0, 0] = compliance
    data['iterations'] = 1
    for side in ('fem', 'pbd'):
        if fixed in (side, 'both'):
            data[side + '_inv_mass'][:] = 0
    result = project(**data)
    sides = [('fem', data['fem_weights'][0]), ('pbd', -data['pbd_weights'][0, 0])]
    terms = [(side, node, float(weight), float(data[side + '_inv_mass'][0, node]))
             for side, weights in sides for node, weight in enumerate(weights)]
    response = sum(weight**2 * mass for _, _, weight, mass in terms)
    assert result.response[0, 0] == response
    assert result.no_response[0, 0] == (response == 0)
    dt = data['timestep']
    for axis in range(3):
        gap = sum(weight * float(data[side + '_position'][0, node, axis]) for side, node, weight, _ in terms)
        dual = -gap / (response + compliance / dt**2) if response else 0
        check(result.multiplier[0, 0, axis], np.asarray(dual))
        for side, node, weight, mass in terms:
            slot = (0, node, axis)
            delta = mass * weight * dual
            for field, increment in [('position', delta), ('velocity', delta / dt)]:
                name = side + '_' + field
                check(getattr(result, name)[slot], np.asarray(float(data[name][slot]) + increment))
            reaction = 0 if mass else -weight * dual / dt
            check(getattr(result, side + '_support_impulse')[slot], np.asarray(reaction))


@pytest.mark.parametrize('order,expected', [([0, 1], [6, 2, 6]), ([1, 0], [4.5, 4.5, 5])])
def test_commits_in_row_order(dtype, order, expected):
    data = scene(dtype)
    data.update(iterations=1, timestep=0.25, particles=np.array([*order, 2])[:, None],
                pbd_weights=np.ones((1, 3, 1), dtype))
    data['constraint_valid'][0, 2] = False
    data['owner'][:] = 0
    data['fem_weights'][:] = [1, 0, 0, 0]
    data['compliance'][:] = 0
    for side in ('fem', 'pbd'):
        data[side + '_position'][:] = 0
        data[side + '_velocity'][:] = 0
        data[side + '_inv_mass'][:] = 1
    data['pbd_position'][0, :2, 0] = [4, 10]
    result = project(**data)
    np.testing.assert_array_equal(result.fem_anchor[0, :2, 0], [expected[0]] * 2)
    np.testing.assert_array_equal(result.pbd_position[0, :2, 0], expected[1:])
    assert result.fem_velocity[0, 0, 0] == 4 * expected[0]


def test_embedded_and_unbound(dtype):
    data = scene(dtype)
    reference = np.vstack((np.zeros(3), np.eye(3), np.ones((2, 3)))).astype(dtype)
    points = np.array([[0.25, 0.25, 0.125], [2, 2, 2], [0, 0, 0]], dtype)
    binding = fem_embedded_surface(reference, data['tets'], points, np.zeros(3, int), data['fem_position'],
                                   data['fem_velocity'], np.zeros((1, 3, 3), dtype))
    data.update(owner=binding.owner, fem_weights=binding.weights, iterations=0)
    result = project(**data)
    np.testing.assert_array_equal(result.no_response, [[False, True, False]])
    check(result.fem_anchor, binding.position.astype(float))
    assert not result.pbd_anchor[0, 1].any()


@pytest.mark.parametrize('case', ['disabled', 'invalid', 'missing', 'zero-weight', 'empty'])
def test_no_transfer(dtype, case):
    data = scene(dtype)
    if case == 'disabled':
        data['constraint_valid'][:] = False
    elif case == 'invalid':
        data['tet_valid'][:] = False
    elif case == 'missing':
        data['owner'][:] = [-1, 2, 999]
        data['tets'] = data['tets'][:0]
        data['tet_valid'] = data['tet_valid'][:, :0]
    elif case == 'zero-weight':
        data['fem_inv_mass'][:, :5] = 0
        data['pbd_weights'][:] = [[0, 0, 1], [0, 1, 0], [0, 1, 0]]
    else:
        for field in ('particles', 'owner', 'fem_weights'):
            data[field] = data[field][:0]
        for field in ('constraint_valid', 'compliance', 'pbd_weights'):
            data[field] = data[field][:, :0]
    if case != 'zero-weight':
        for field in ('fem_weights', 'pbd_weights', 'compliance'):
            data[field][:] = np.nan
    result = project(**data)
    assert result.no_response.all()
    for name in result._fields[:4]:
        assert getattr(result, name).tobytes() == data[name].tobytes()
    for field in (*result[4:6], result.response, result.multiplier):
        assert not field.any()
    if case != 'zero-weight':
        assert not result.fem_anchor.any() and not result.pbd_anchor.any()


@pytest.mark.parametrize('field,value', [('iterations', -1), ('timestep', 0), ('compliance', -1),
                                         ('pbd_weights', np.nan), ('fem_weights', 0.5), ('fem_inv_mass', -1),
                                         ('particles', 0), ('tets', 1)])
def test_invalid_inputs(dtype, field, value):
    data = scene(dtype)
    if isinstance(data[field], np.ndarray):
        data[field][:] = value
    else:
        data[field] = value
    with pytest.raises(ValueError):
        project(**data)
