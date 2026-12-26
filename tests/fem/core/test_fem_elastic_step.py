"""Independent affine interpolation and element-by-element step checks.

End-to-end checks of the same fused step in both instruction simulators.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.fem.core.fem_elastic_step.reference import fem_elastic_step
from neuron_sim.fem.core.fem_elastic_step.reference import fem_elastic_step as numpy_ref
from tests.support import compiled as compiled_support


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _case(dtype, nenv=1):
    reference = np.array([
        [0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1],
        [-1, 0, 0], [0, -2, 0], [0, 0, -1], [3, 2, 1],
    ], dtype=dtype)
    tets = np.array([[0, 1, 2, 3], [2, 1, 3, 4], [5, 6, 0, 7]])
    rng = np.random.default_rng(10010)
    shape = (nenv, len(reference), 3)
    fixed = np.zeros(shape[:2], bool)
    fixed[np.arange(nenv), np.arange(nenv) % 5] = True
    return dict(
        reference=reference, tets=tets, position=reference + rng.uniform(-0.125, 0.125, shape).astype(dtype),
        velocity=rng.uniform(-0.5, 0.5, shape).astype(dtype), acceleration=rng.uniform(-2, 2, shape).astype(dtype),
        lame_lambda=np.array([2, 1, 3], dtype), lame_mu=np.array([1, 2, 1.5], dtype),
        bulk=np.array([0.5, 0.25, 1], dtype), shear=np.array([0.25, 1, 0.5], dtype),
        density=rng.uniform(2, 5, (nenv, 3)).astype(dtype), valid=np.ones((nenv, 3), bool), fixed=fixed,
        dt=np.linspace(0.03125, 0.0625, nenv, dtype=dtype)[:, None],
    )


def _reference(reference, tets, position, velocity, lame_lambda, lame_mu, bulk, shear, density,
               acceleration, valid, fixed, dt):
    nenv, nnode = position.shape[:2]
    valid = np.broadcast_to(valid, (nenv, len(tets)))
    fixed = np.broadcast_to(fixed, (nenv, nnode))
    density = np.broadcast_to(density, valid.shape)
    dt = np.broadcast_to(dt, fixed.shape)
    tensors = ('viscous.gradient', 'viscous.gradient_rate', 'strain', 'viscous.strain_rate',
               'second_piola', 'viscous.second_piola', 'first_piola', 'viscous.first_piola')
    expected = {key: np.zeros((*valid.shape, 3, 3)) for key in tensors}
    for key in ('elastic_force', 'viscous.element_force', 'mass_load.element_load'):
        expected[key] = np.zeros((*valid.shape, 4, 3))
    for key in ('nodal.internal_force', 'viscous.nodal_force', 'mass_load.nodal_load'):
        expected[key] = np.zeros_like(position)
    expected['mass_load.volume'] = np.zeros(len(tets))
    expected['mass_load.element_mass'] = np.zeros(valid.shape)
    mass = expected['mass_load.nodal_mass'] = np.zeros((nenv, nnode))
    identity = np.eye(3)
    for elem, nodes in enumerate(tets):
        affine = np.column_stack((reference[nodes], np.ones(4)))
        volume = abs(np.linalg.det(affine)) / 6
        expected['mass_load.volume'][elem] = volume
        basis = np.linalg.solve(affine, np.eye(4))[:3]
        for env in np.flatnonzero(valid[:, elem]):
            local_pos = position[env, nodes]
            local_vel = velocity[env, nodes]
            gradient = local_pos.T @ basis.T
            rate = local_vel.T @ basis.T
            strain = (gradient.T @ gradient - identity) / 2
            plus, minus = gradient + rate, gradient - rate
            change = (plus.T @ plus - minus.T @ minus) / 4
            stress = lame_lambda[elem] * strain.trace() * identity + 2 * lame_mu[elem] * strain
            pressure = (bulk[elem] - 2 * shear[elem] / 3) * change.trace()
            damping = pressure * identity + 2 * shear[elem] * change
            first, viscous = gradient @ stress, gradient @ damping
            values = gradient, rate, strain, change, stress, damping, first, viscous
            for key, value in zip(tensors, values, strict=True):
                expected[key][env, elem] = value
            weight = volume * density[env, elem]
            expected['mass_load.element_mass'][env, elem] = weight
            loads = weight * (np.eye(4) + 1) @ acceleration[env, nodes] / 20
            expected['mass_load.element_load'][env, elem] = loads
            for local, node in enumerate(nodes):
                elastic = -volume * (first @ basis[:, local])
                drag = -volume * (viscous @ basis[:, local])
                expected['elastic_force'][env, elem, local] = elastic
                expected['viscous.element_force'][env, elem, local] = drag
                expected['viscous.nodal_force'][env, node] += drag
                expected['nodal.internal_force'][env, node] += elastic + drag
                mass[env, node] += weight / 4
                expected['mass_load.nodal_load'][env, node] += loads[local]
    total = expected['nodal.internal_force'] + expected['mass_load.nodal_load']
    inverse = np.zeros_like(mass)
    mobile = ~fixed & (mass > 0)
    inverse[mobile] = 1 / mass[mobile]
    expected['mass_load.inv_mass'] = inverse
    expected['nodal.total_force'] = total
    expected['reaction'] = np.where(fixed[..., None], -total, 0)
    speed = velocity + (dt * inverse)[..., None] * total
    expected['nodal.velocity'] = speed
    expected['nodal.position'] = position + np.where(fixed, 0, dt)[..., None] * speed
    return expected


def _check(case):
    dtype = case['position'].dtype
    inputs = {key: value.astype(np.float64) if value.dtype.kind == 'f' else value for key, value in case.items()}
    expected = _reference(**inputs)
    result = fem_elastic_step(**case)
    tol = 32 * np.finfo(dtype).eps
    for path, target in expected.items():
        actual = result
        for field in path.split('.'):
            actual = getattr(actual, field)
        assert actual.dtype == dtype and actual.shape == target.shape, path
        np.testing.assert_allclose(actual, target, atol=tol, rtol=tol, err_msg=path, equal_nan=False)
    return result


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_shared_nodes(dtype, nenv):
    case = _case(dtype, nenv)
    case['valid'][1::2, 1] = False
    case['valid'][2::3, 2] = False
    result = _check(case)
    fixed = case['fixed']
    np.testing.assert_array_equal(result.nodal.position[fixed], case['position'][fixed])
    np.testing.assert_array_equal(result.nodal.velocity[fixed], case['velocity'][fixed])
    np.testing.assert_array_equal(result.reaction[fixed], -result.nodal.total_force[fixed])


@pytest.mark.parametrize('mode', ['off', 'bulk', 'shear', 'rest'])
def test_damping(dtype, mode):
    case = _case(dtype, 7)
    if mode in ('off', 'shear'):
        case['bulk'].fill(0)
    if mode in ('off', 'bulk'):
        case['shear'].fill(0)
    if mode == 'rest':
        case['velocity'].fill(0)
    result = _check(case)
    power = (result.viscous.nodal_force * case['velocity']).sum(axis=(1, 2))
    if mode in ('off', 'rest'):
        np.testing.assert_array_equal(result.viscous.element_force, 0)
    else:
        assert np.all(power < 0)


def test_two_steps(dtype):
    case = _case(dtype, 7)
    before = {key: value.copy() for key, value in case.items()}
    first = _check(case)
    for key, value in before.items():
        np.testing.assert_array_equal(case[key], value)
    case.update(position=first.nodal.position, velocity=first.nodal.velocity)
    case['acceleration'].fill(0)
    case['dt'] *= 2
    second = _check(case)
    assert np.any(second.second_piola != first.second_piola)
    assert np.any(second.viscous.gradient_rate != first.viscous.gradient_rate)


def test_common_translation(dtype):
    case = _case(dtype)
    case['position'][:] = case['reference'] + [2, -1, 4]
    case['velocity'][:] = [1, 2, -3]
    case['acceleration'][:] = [0, -8, 4]
    case['density'].fill(12)
    case['fixed'] = case['fixed'][0]
    result = _check(case)
    np.testing.assert_array_equal(result.nodal.internal_force, 0)
    np.testing.assert_array_equal(result.reaction[0, 0], [0, 12, -6])
    np.testing.assert_array_equal(result.nodal.velocity[0, 1:8], [[1, 1.75, -2.875]] * 7)


@pytest.mark.parametrize('scale', [0, -1])
def test_current_flat_or_inverted(dtype, scale):
    case = _case(dtype)
    case['position'][:] = case['reference'] * [1.25, 1, scale]
    result = _check(case)
    assert np.all(result.strain[0, :, 0, 0] > 0)


@pytest.mark.parametrize('active', [True, False])
def test_singular_reference(dtype, active):
    case = _case(dtype)
    case['tets'][2, 3] = 0
    case['valid'][0, 2] = active
    with pytest.raises(ValueError, match='reference volume'):
        fem_elastic_step(**case)


def test_masked_material(dtype):
    case = _case(dtype, 7)
    case['valid'][:, 2] = False
    case['valid'] = case['valid'][0]
    for field in ('lame_lambda', 'lame_mu', 'bulk', 'shear', 'density'):
        case[field][..., 2] = np.nan
    case['acceleration'][:, 5:8] = np.nan
    result = _check(case)
    np.testing.assert_array_equal(result.elastic_force[:, 2], 0)
    np.testing.assert_array_equal(result.viscous.element_force[:, 2], 0)


@pytest.mark.parametrize('mode', ['zero_dt', 'withdraw', 'massless', 'fixed'])
def test_node_limits(dtype, mode):
    case = _case(dtype)
    if mode == 'zero_dt':
        case['dt'].fill(0)
    elif mode == 'withdraw':
        case['valid'].fill(False)
    elif mode == 'massless':
        case['density'].fill(0)
    else:
        case['fixed'].fill(True)
    result = _check(case)
    np.testing.assert_array_equal(result.nodal.velocity, case['velocity'])
    if mode in ('zero_dt', 'fixed'):
        np.testing.assert_array_equal(result.nodal.position, case['position'])


CASES = ('rest', 'translation', 'uniform', 'stretch', 'shear', 'bulk', 'elastic', 'shared', 'fixed', 'zero_dt',
         'massless', 'disabled', 'masked', 'collapse', 'invert', 'skew', 'nonfinite', 'damping', 'handoff',
         'switch', 'tail', 'large')
LIMIT = 16 * np.finfo(np.float32).eps


def frame(case):
    nenv = {'rest': 1, 'uniform': 1, 'tail': 129, 'handoff': 129, 'large': 2049}.get(case, 7)
    reference = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1], [3, 2, 1]], np.float32)
    tets = np.array([[0, 1, 2, 3], [1, 2, 0, 4]], np.int32)
    if case == 'skew':
        reference[1:5] = [[1.2, .1, .2], [.3, 1.3, .1], [.1, .4, .9], [-.3, .2, -1.4]]
        tets = tets[::-1]
    rng = np.random.default_rng(110)
    shape = (nenv, len(reference), 3)
    position = reference + rng.uniform(-.125, .125, shape).astype(np.float32)
    velocity = rng.uniform(-.5, .5, shape).astype(np.float32)
    acceleration = rng.uniform(-2, 2, shape).astype(np.float32)
    valid = np.ones((nenv, len(tets)), bool)
    fixed = np.zeros(shape[:2], bool)
    fixed[np.arange(nenv), np.arange(nenv) % 5] = True
    density = rng.uniform(2, 5, valid.shape).astype(np.float32)
    dt = rng.uniform(.01, .04, fixed.shape).astype(np.float32)
    lame_lambda, lame_mu, bulk, shear = np.array([[2, 1], [1, 2], [.5, .25], [.25, 1]], np.float32)
    if case in ('rest', 'translation', 'uniform'):
        position[:] = reference
        velocity[:] = 0
        acceleration[:] = 0
        dt[:] = .125
        density[:] = 24
        if case == 'translation':
            velocity[:] = [1, -2, 3]
            fixed[:] = False
        if case == 'uniform':
            acceleration[:] = [1, -2, 3]
    elif case in ('stretch', 'collapse', 'invert'):
        position[:] = reference * [1.25, 1, {'stretch': 1, 'collapse': 0, 'invert': -1}[case]]
        velocity[:] = 0
        acceleration[:] = 0
    elif case in ('shear', 'bulk'):
        position[:] = reference
        velocity[:] = reference
        if case == 'shear':
            bulk[:] = 0
            velocity[:] = 0
            velocity[..., 0] = reference[:, 1]
        else:
            shear[:] = 0
    elif case == 'elastic':
        bulk[:] = shear[:] = 0
    elif case == 'fixed':
        fixed[:] = True
        velocity[:, 0, 1] = -0.
    elif case == 'zero_dt':
        dt[:, ::2] = -0.
        dt[:, 1::2] = 0.
    elif case == 'massless':
        density[:] = 0
    elif case == 'disabled':
        valid[:] = False
    elif case == 'masked':
        valid[:, 1] = False
        density[:, 1] = lame_lambda[1] = shear[1] = np.nan
        acceleration[:, 4] = np.inf
    elif case == 'nonfinite':
        velocity[1, 2, 0] = np.nan
        acceleration[3, 4] = [np.inf, -np.inf, np.nan]
        position[5, 5, 0] = np.inf
    elif case in ('tail', 'large', 'switch'):
        valid[1::4, 0] = False
        valid[2::4, 1] = False
        valid[3::4] = False
    return reference, tets, dict(position=position, velocity=velocity, lame_lambda=lame_lambda, lame_mu=lame_mu,
                                 bulk=bulk, shear=shear, density=density, acceleration=acceleration, valid=valid,
                                 fixed=fixed, dt=dt)


@pytest.fixture(params=['level1', pytest.param('level2', marks=pytest.mark.compiled)])
def launch(request, tmp_path, monkeypatch):
    if request.param == 'level1':
        from tests.support.kernel_contract_checks import simulator_only

        def simulate(program, ports):
            with simulator_only():
                return program.simulate_batch(*ports)
        return simulate

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    helper = compiled_support.namespace()

    def compiled(program, ports):
        folder = tmp_path / f'batch-{len(list(tmp_path.iterdir()))}'
        folder.mkdir()
        neff, results = helper['compile_trn2'](program.function, *ports, artifacts_dir=str(folder),
                                               simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert helper['instruction_counts'](folder)['TENSOR_TENSOR'] > 0
        return results

    return compiled


def execute(program, data, launch):
    bound = program.bind(**data)
    width = 128 * program.G
    batches = []
    for start, ports in zip(range(0, bound.nenv, width), program.batches(bound), strict=True):
        indices = np.arange(start, start + width)
        indices[indices >= bound.nenv] = 0
        for name, port, dtype in zip(program.reads, ports, program.dtypes, strict=True):
            source = data[name]
            if port.shape[-1] == 1:
                source = np.broadcast_to(source, (bound.nenv, port.shape[2]))
            np.testing.assert_array_equal(port, source[indices].reshape(port.shape).astype(dtype), strict=True)
        outputs = launch(program, ports)
        assert all(field.shape[:2] == (128, program.G) for field in outputs)
        batches.append([field.reshape(width, -1)[:bound.nenv - start] for field in outputs])
    return dict(zip(program.writes, (np.concatenate(parts) for parts in zip(*batches, strict=True)), strict=True))


def check(case, step, outputs, expected, data, tets):
    valid, fixed = data['valid'], data['fixed']
    targets = dict(zip(expected._fields[:4], expected[:4], strict=True))
    targets.update(('viscous_' + name, value) for name, value in expected.viscous._asdict().items())
    targets.update(expected.mass_load._asdict(), volume=np.broadcast_to(expected.mass_load.volume, valid.shape))
    targets.update(expected.nodal._asdict(), reaction=expected.reaction)
    assert tuple(outputs) == (*targets, 'valid_out', 'fixed_out', 'bad_env')
    for name, mask in (('valid_out', valid), ('fixed_out', fixed)):
        np.testing.assert_array_equal(outputs[name], mask.astype(np.int32), strict=True)
    bad = np.zeros(len(valid), bool)
    worst = (0., '', 0)
    for name, target in targets.items():
        actual = outputs[name] = outputs[name].reshape(target.shape)
        assert actual.dtype == target.dtype == np.float32
        finite = np.isfinite(target)
        bad |= ~finite.reshape(len(valid), -1).all(axis=1)
        np.testing.assert_array_equal(np.isfinite(actual), finite, err_msg=name)
        np.testing.assert_array_equal(actual[~finite], target[~finite], strict=True, err_msg=name)
        if target.shape[1] == len(tets) and name != 'volume':
            np.testing.assert_array_equal(actual[~valid], 0, err_msg=name)
        if case in ('rest', 'translation', 'uniform') or name in ('inv_mass', 'nodal_mass', 'element_mass'):
            np.testing.assert_array_equal(actual[target == 0], 0, err_msg=name)
        ratio = np.zeros(target.shape, np.float64)
        values = target[finite].astype(np.float64)
        ratio[finite] = np.abs(actual[finite] - values) / (1 + np.abs(values))
        index = np.unravel_index(ratio.argmax(), ratio.shape)
        worst = max(worst, (float(ratio[index]), name, int(index[0])))
    assert worst[0] <= float(LIMIT), (case, step, worst)
    np.testing.assert_array_equal(outputs['bad_env'], bad[:, None].astype(np.int32), strict=True)
    hold = fixed | (data['dt'] == 0)
    for name in ('position', 'velocity'):
        np.testing.assert_array_equal(outputs[name][hold].view(np.uint32), data[name][hold].view(np.uint32))
    np.testing.assert_array_equal(outputs['reaction'][~fixed], 0)
    np.testing.assert_array_equal(outputs['reaction'][fixed], -outputs['total_force'][fixed])
    connected = np.zeros_like(fixed)
    for elem, nodes in enumerate(tets):
        connected[:, nodes] |= valid[:, elem, None]
    for name in ('internal_force', 'total_force', 'viscous_nodal_force', 'nodal_load'):
        np.testing.assert_array_equal(outputs[name][~connected], 0)
    no_mass = (expected.mass_load.inv_mass == 0) & ~fixed
    np.testing.assert_array_equal(outputs['velocity'][no_mass], data['velocity'][no_mass])
    if case == 'uniform':
        np.testing.assert_array_equal(outputs['nodal_mass'][0], [2, 2, 2, 1, 1, 0])
        np.testing.assert_array_equal(outputs['reaction'][0, 0], [-2, 4, -6])
        exact = np.array([.125, -.25, .375])
        assert np.all(np.abs(outputs['velocity'][0, 1] - exact) <= LIMIT * (1 + np.abs(exact)))
    if case == 'translation':
        np.testing.assert_array_equal(outputs['position'], data['position'] + .125 * data['velocity'])
    if case == 'elastic':
        np.testing.assert_array_equal(outputs['viscous_element_force'], 0)


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
@np.errstate(invalid='ignore')
def test_step(case, launch):
    from neuron_sim.fem.core.fem_elastic_step import kernel as fem
    from neuron_sim.runtime.conv import CAPACITY

    reference, tets, data = frame(case)
    program = fem.build(reference, tets, G={'large': 16, 'skew': 2}.get(case, 1))
    assert 0 < program.sbuf_peak <= CAPACITY
    assert program.instructions['DMA'] == len(program.reads) + 2 + len(program.writes)
    expected = numpy_ref(reference, tets, **data)
    first = execute(program, data, launch)
    check(case, 1, first, expected, data, tets)
    if case == 'damping':
        data['bulk'] *= 2
        data['shear'][:] = 0
        expected = numpy_ref(reference, tets, **data)
    elif case in ('handoff', 'switch'):
        data.update(position=first['position'], velocity=first['velocity'])
        if case == 'switch':
            data.update(valid=~data['valid'], fixed=~data['fixed'])
        next_frame = dict(data, position=expected.nodal.position, velocity=expected.nodal.velocity)
        expected = numpy_ref(reference, tets, **next_frame)
    else:
        return
    second = execute(program, data, launch)
    check(case, 2, second, expected, data, tets)
    if case == 'damping':
        for name in ('elastic_force', 'nodal_load', 'inv_mass'):
            np.testing.assert_array_equal(first[name], second[name])
        assert np.any(first['viscous_element_force'] != second['viscous_element_force'])
        assert np.any(first['velocity'] != second['velocity'])


@pytest.mark.simulator
def test_level1_wrapper():
    from neuron_sim.fem.core.fem_elastic_step import kernel as fem
    from tests.support.kernel_contract_checks import simulator_only

    reference, tets, data = frame('tail')
    data.update(valid=True, fixed=False, density=3., dt=.03125)
    with simulator_only():
        result = fem.fem_elastic_step(reference, tets, **data)
    expected = numpy_ref(reference, tets, **data)
    for actual, target in zip(result, expected, strict=True):
        if not isinstance(target, tuple):
            actual, target = (actual,), (target,)
        else:
            assert actual._fields == target._fields
        for field, value in zip(actual, target, strict=True):
            assert field.shape == value.shape and field.dtype == value.dtype
            ref = value.astype(np.float64)
            assert np.all(np.abs(field - ref) <= LIMIT * (1 + np.abs(ref)))
    reference[3] = reference[0]
    with pytest.raises(ValueError, match='reference volume'):
        fem.build(reference, tets)
